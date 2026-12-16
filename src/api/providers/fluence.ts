import { Anthropic } from "@anthropic-ai/sdk"
import OpenAI from "openai"

import {
	FLUENCE_DEFAULT_BASE_URL,
	fluenceDefaultModelId,
	fluenceDefaultModelInfo,
	type ModelInfo,
	type ModelRecord,
} from "@roo-code/types"

import type { ApiHandlerOptions } from "../../shared/api"
import { calculateApiCostOpenAI } from "../../shared/cost"

import { convertToOpenAiMessages } from "../transform/openai-format"
import { addCacheBreakpoints as addAnthropicCacheBreakpoints } from "../transform/caching/anthropic"
import { ApiStream, ApiStreamUsageChunk } from "../transform/stream"
import { getModelParams } from "../transform/model-params"

import { DEFAULT_HEADERS } from "./constants"
import { getModels, getModelsFromCache } from "./fetchers/modelCache"
import { BaseProvider } from "./base-provider"
import type { SingleCompletionHandler, ApiHandlerCreateMessageMetadata } from "../index"
import { handleOpenAIError } from "./utils/openai-error-handler"
import { applyRouterToolPreferences } from "./utils/router-tool-preferences"

const FLUENCE_REASONING_EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"] as const

type FluenceReasoningEffort = (typeof FLUENCE_REASONING_EFFORTS)[number]

type FluenceChatCompletionParamsStreaming = Omit<
	OpenAI.Chat.Completions.ChatCompletionCreateParamsStreaming,
	"reasoning_effort"
> & {
	reasoning_effort?: FluenceReasoningEffort
}

interface FluenceUsage extends OpenAI.CompletionUsage {
	cache_creation_input_tokens?: number
	cache_read_input_tokens?: number
	cost?: number
	prompt_tokens_details?: OpenAI.CompletionUsage.PromptTokensDetails & {
		cache_write_tokens?: number
		caching_tokens?: number
	}
}

export class FluenceHandler extends BaseProvider implements SingleCompletionHandler {
	protected options: ApiHandlerOptions
	protected models: ModelRecord = {}
	private client: OpenAI
	private readonly providerName = "Fluence"

	constructor(options: ApiHandlerOptions) {
		super()

		this.options = options

		const apiKey = this.options.fluenceApiKey ?? "not-provided"

		this.client = new OpenAI({
			baseURL: FLUENCE_DEFAULT_BASE_URL,
			apiKey,
			defaultHeaders: DEFAULT_HEADERS,
		})
	}

	public async fetchModel() {
		this.models = await getModels({ provider: "fluence", apiKey: this.options.fluenceApiKey })
		return this.getModel()
	}

	private supportsTemperature(modelId: string, info: ModelInfo): boolean {
		if (info.supportsTemperature === false) {
			return false
		}

		const normalized = modelId.toLowerCase().replace(/^~/, "")
		const baseName = normalized.includes("/") ? normalized.split("/").slice(1).join("/") : normalized

		// OpenAI o1 / o3 / o4 reasoning-only models reject temperature parameters.
		return !/^o[134](?:$|[-.])/.test(baseName)
	}

	private resolveTemperature(modelId: string, info: ModelInfo): number | undefined {
		if (!this.supportsTemperature(modelId, info)) {
			return undefined
		}

		// Only pass temperature when explicitly configured by the user so reasoning
		// models and provider defaults are respected.
		return this.options.modelTemperature ?? undefined
	}

	override getModel() {
		const id = this.options.fluenceModelId ?? fluenceDefaultModelId
		const cachedInfo = this.models[id] ?? getModelsFromCache("fluence")?.[id] ?? fluenceDefaultModelInfo
		const info = applyRouterToolPreferences(id, cachedInfo)

		const params = getModelParams({
			format: "openai",
			modelId: id,
			model: info,
			settings: this.options,
			defaultTemperature: 0,
		})

		return { id, info, ...params, temperature: this.resolveTemperature(id, info) }
	}

	protected processUsageMetrics(usage: unknown, modelInfo?: ModelInfo): ApiStreamUsageChunk {
		const fluenceUsage = usage as FluenceUsage
		const inputTokens = fluenceUsage?.prompt_tokens || 0
		const outputTokens = fluenceUsage?.completion_tokens || 0
		const cacheWriteTokens =
			fluenceUsage?.cache_creation_input_tokens ??
			fluenceUsage?.prompt_tokens_details?.cache_write_tokens ??
			fluenceUsage?.prompt_tokens_details?.caching_tokens ??
			0
		const cacheReadTokens =
			fluenceUsage?.prompt_tokens_details?.cached_tokens ?? fluenceUsage?.cache_read_input_tokens ?? 0
		const reasoningTokens = fluenceUsage?.completion_tokens_details?.reasoning_tokens

		const totalCost =
			typeof fluenceUsage?.cost === "number"
				? fluenceUsage.cost
				: modelInfo
					? calculateApiCostOpenAI(modelInfo, inputTokens, outputTokens, cacheWriteTokens, cacheReadTokens)
							.totalCost
					: 0

		return {
			type: "usage",
			inputTokens,
			outputTokens,
			cacheWriteTokens,
			cacheReadTokens,
			...(reasoningTokens !== undefined ? { reasoningTokens } : {}),
			totalCost,
		}
	}

	override async *createMessage(
		systemPrompt: string,
		messages: Anthropic.Messages.MessageParam[],
		metadata?: ApiHandlerCreateMessageMetadata,
	): ApiStream {
		const {
			id: model,
			info,
			maxTokens: max_tokens,
			temperature,
			reasoningEffort: reasoning_effort,
		} = await this.fetchModel()

		const openAiMessages: OpenAI.Chat.ChatCompletionMessageParam[] = [
			{ role: "system", content: systemPrompt },
			...convertToOpenAiMessages(messages),
		]

		if (info.supportsPromptCache && model.replace(/^~/, "").startsWith("anthropic/")) {
			addAnthropicCacheBreakpoints(systemPrompt, openAiMessages)
		}

		const allowedEffort = (FLUENCE_REASONING_EFFORTS as readonly string[]).includes(reasoning_effort as string)
			? (reasoning_effort as FluenceReasoningEffort)
			: undefined

		const completionParams: FluenceChatCompletionParamsStreaming = {
			messages: openAiMessages,
			model,
			...(max_tokens && max_tokens > 0 && { max_tokens }),
			...(temperature !== undefined && { temperature }),
			...(allowedEffort && { reasoning_effort: allowedEffort }),
			stream: true,
			stream_options: { include_usage: true },
			tools: this.convertToolsForOpenAI(metadata?.tools),
			tool_choice: metadata?.tool_choice,
			...(metadata?.tools && { parallel_tool_calls: metadata?.parallelToolCalls ?? true }),
		}

		let stream
		try {
			stream = await this.client.chat.completions.create(
				completionParams as OpenAI.Chat.Completions.ChatCompletionCreateParamsStreaming,
			)
		} catch (error) {
			throw handleOpenAIError(error, this.providerName)
		}

		let lastUsage: FluenceUsage | undefined = undefined

		for await (const chunk of stream) {
			const delta = chunk.choices?.[0]?.delta

			if (delta?.content) {
				yield { type: "text", text: delta.content }
			}

			if (delta) {
				const reasoningText =
					"reasoning_content" in delta && typeof (delta as any).reasoning_content === "string"
						? ((delta as any).reasoning_content as string)
						: "reasoning" in delta && typeof (delta as any).reasoning === "string"
							? ((delta as any).reasoning as string)
							: undefined

				if (reasoningText) {
					yield { type: "reasoning", text: reasoningText }
				}
			}

			if (delta && "tool_calls" in delta && Array.isArray(delta.tool_calls)) {
				for (const toolCall of delta.tool_calls) {
					yield {
						type: "tool_call_partial",
						index: toolCall.index,
						id: toolCall.id,
						name: toolCall.function?.name,
						arguments: toolCall.function?.arguments,
					}
				}
			}

			if (chunk.usage) {
				lastUsage = chunk.usage as FluenceUsage
			}
		}

		if (lastUsage) {
			yield this.processUsageMetrics(lastUsage, info)
		}
	}

	async completePrompt(prompt: string): Promise<string> {
		const { id: model, maxTokens: max_tokens, temperature } = await this.fetchModel()

		const completionParams: OpenAI.Chat.ChatCompletionCreateParamsNonStreaming = {
			model,
			...(max_tokens && max_tokens > 0 && { max_tokens }),
			messages: [{ role: "user", content: prompt }],
			...(temperature !== undefined && { temperature }),
		}

		let response: OpenAI.Chat.ChatCompletion
		try {
			response = await this.client.chat.completions.create(completionParams)
		} catch (error) {
			throw handleOpenAIError(error, this.providerName)
		}

		return response.choices?.[0]?.message?.content || ""
	}
}

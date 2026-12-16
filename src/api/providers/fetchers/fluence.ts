import axios from "axios"
import { z } from "zod"

import { FLUENCE_DEFAULT_BASE_URL, type ModelInfo, type ModelRecord } from "@roo-code/types"

import { DEFAULT_HEADERS } from "../constants"

const fluencePricingSchema = z.object({
	input: z.union([z.string(), z.number()]).optional(),
	output: z.union([z.string(), z.number()]).optional(),
	cache_read: z.union([z.string(), z.number()]).optional(),
	cache_write: z.union([z.string(), z.number()]).optional(),
})

const fluenceProtocolLimitSchema = z.object({
	context_length: z.number().optional(),
	max_output_tokens: z.number().optional(),
})

const fluenceProtocolPricingSchema = z.object({
	pricing: fluencePricingSchema.optional(),
	context_length: z.number().optional(),
})

const fluenceModelSchema = z.object({
	id: z.string(),
	name: z.string().optional(),
	description: z.string().optional(),
	context_length: z.number().optional(),
	max_output_tokens: z.number().optional(),
	protocol_limits: z.record(z.string(), fluenceProtocolLimitSchema).optional(),
	protocols: z.array(z.string()).optional(),
	pricing: fluencePricingSchema.optional(),
	protocol_pricing: z.record(z.string(), fluenceProtocolPricingSchema).optional(),
	reasoning: z.boolean().optional(),
	tools: z.boolean().optional(),
	supports_vision: z.boolean().optional(),
	vision: z.boolean().optional(),
})

export type FluenceModel = z.infer<typeof fluenceModelSchema>

const fluenceModelsResponseSchema = z.object({
	data: z.array(fluenceModelSchema),
})

/**
 * Fluence `/v1/models` returns prices as decimal strings in USD per 1M tokens,
 * which matches Roo Code's `ModelInfo` unit directly (no 1e6 scaling needed).
 */
export function parseFluencePrice(price: string | number | undefined): number | undefined {
	if (price === undefined || price === null || price === "") {
		return undefined
	}

	const parsed = typeof price === "number" ? price : parseFloat(price)
	return Number.isFinite(parsed) && parsed >= 0 ? parsed : undefined
}

export function parseFluenceModel(rawModel: FluenceModel): ModelInfo | null {
	if (!rawModel.id) {
		return null
	}

	// Skip models that do not support the OpenAI-compatible chat/completions protocol.
	if (
		Array.isArray(rawModel.protocols) &&
		rawModel.protocols.length > 0 &&
		!rawModel.protocols.includes("chat/completions")
	) {
		return null
	}

	// Skip models that explicitly do not support tool calling.
	if (rawModel.tools === false) {
		return null
	}

	const chatLimits = rawModel.protocol_limits?.["chat/completions"]
	const rawContextWindow = chatLimits?.context_length ?? rawModel.context_length
	const contextWindow =
		typeof rawContextWindow === "number" && Number.isFinite(rawContextWindow) && rawContextWindow > 0
			? rawContextWindow
			: 128_000

	const rawMaxTokens = chatLimits?.max_output_tokens ?? rawModel.max_output_tokens
	const maxTokens =
		typeof rawMaxTokens === "number" && Number.isFinite(rawMaxTokens) && rawMaxTokens > 0
			? rawMaxTokens
			: Math.ceil(contextWindow * 0.2)

	const pricing = rawModel.protocol_pricing?.["chat/completions"]?.pricing ?? rawModel.pricing
	const inputPrice = parseFluencePrice(pricing?.input)
	const outputPrice = parseFluencePrice(pricing?.output)
	const cacheReadsPrice = parseFluencePrice(pricing?.cache_read)
	const cacheWritesPrice = parseFluencePrice(pricing?.cache_write)

	// Models with prompt caching on Fluence have a discounted cache_read rate relative to input.
	const supportsPromptCache =
		cacheReadsPrice !== undefined && (inputPrice === undefined || cacheReadsPrice < inputPrice)

	return {
		maxTokens,
		contextWindow,
		supportsImages: Boolean(rawModel.supports_vision ?? rawModel.vision ?? false),
		supportsPromptCache,
		...(rawModel.reasoning ? { supportsReasoningEffort: true } : {}),
		...(inputPrice !== undefined ? { inputPrice } : {}),
		...(outputPrice !== undefined ? { outputPrice } : {}),
		...(cacheWritesPrice !== undefined ? { cacheWritesPrice } : {}),
		...(cacheReadsPrice !== undefined ? { cacheReadsPrice } : {}),
		description: rawModel.description || rawModel.name || rawModel.id,
	}
}

export async function getFluenceModels(apiKey?: string | null): Promise<ModelRecord> {
	const models: ModelRecord = {}

	try {
		const headers: Record<string, string> = {
			...DEFAULT_HEADERS,
		}

		if (apiKey) {
			headers["Authorization"] = `Bearer ${apiKey}`
		}

		const response = await axios.get(`${FLUENCE_DEFAULT_BASE_URL}/models`, { headers })
		const result = fluenceModelsResponseSchema.safeParse(response.data)
		const rawModels = result.success ? result.data.data : response.data?.data

		if (!result.success) {
			console.error(`Fluence models response is invalid ${JSON.stringify(result.error.format())}`)
		}

		if (!Array.isArray(rawModels)) {
			return models
		}

		for (const rawModel of rawModels) {
			const parsed = parseFluenceModel(rawModel)
			if (parsed) {
				models[rawModel.id] = parsed
			}
		}
	} catch (error) {
		console.error(`Error fetching Fluence models: ${JSON.stringify(error, Object.getOwnPropertyNames(error), 2)}`)
	}

	return models
}

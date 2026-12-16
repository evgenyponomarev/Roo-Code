// npx vitest run src/api/providers/__tests__/fluence.spec.ts

import { Anthropic } from "@anthropic-ai/sdk"
import OpenAI from "openai"

import { FLUENCE_DEFAULT_BASE_URL, fluenceDefaultModelId } from "@roo-code/types"

import { FluenceHandler } from "../fluence"
import { ApiHandlerOptions } from "../../../shared/api"
import { Package } from "../../../shared/package"
import { ApiHandlerCreateMessageMetadata } from "../../index"

const mockCreate = vitest.fn()

vitest.mock("openai", () => {
	return {
		default: vitest.fn().mockImplementation(() => ({
			chat: {
				completions: {
					create: mockCreate,
				},
			},
		})),
	}
})

vitest.mock("../fetchers/modelCache", () => ({
	getModels: vitest.fn().mockImplementation(() =>
		Promise.resolve({
			"anthropic/claude-sonnet-4.6": {
				maxTokens: 128_000,
				contextWindow: 1_000_000,
				supportsImages: false,
				supportsPromptCache: true,
				supportsReasoningEffort: true,
				inputPrice: 1.6668,
				outputPrice: 8.334,
				cacheWritesPrice: 2.0835,
				cacheReadsPrice: 0.16668,
				description: "Anthropic: Claude Sonnet 4.6",
			},
			"openai/gpt-5.4": {
				maxTokens: 128_000,
				contextWindow: 1_050_000,
				supportsImages: true,
				supportsPromptCache: true,
				supportsReasoningEffort: true,
				inputPrice: 1.389,
				outputPrice: 8.334,
				cacheWritesPrice: 1.389,
				cacheReadsPrice: 0.1389,
				description: "OpenAI: GPT-5.4",
			},
			"openai/o3-mini": {
				maxTokens: 65_536,
				contextWindow: 200_000,
				supportsImages: false,
				supportsPromptCache: true,
				supportsReasoningEffort: true,
				inputPrice: 1.1,
				outputPrice: 4.4,
				description: "OpenAI: o3-mini",
			},
			"openai/o4-mini": {
				maxTokens: 100_000,
				contextWindow: 200_000,
				supportsImages: true,
				supportsPromptCache: true,
				supportsReasoningEffort: true,
				inputPrice: 1.1,
				outputPrice: 4.4,
				description: "OpenAI: o4-mini",
			},
		}),
	),
	getModelsFromCache: vitest.fn().mockReturnValue(undefined),
}))

describe("FluenceHandler", () => {
	const mockOptions: ApiHandlerOptions = {
		fluenceApiKey: "fl-test-key",
		fluenceModelId: "anthropic/claude-sonnet-4.6",
	}

	beforeEach(() => vitest.clearAllMocks())

	it("initializes OpenAI client with Fluence base URL and default headers", () => {
		const handler = new FluenceHandler(mockOptions)
		expect(handler).toBeInstanceOf(FluenceHandler)

		expect(OpenAI).toHaveBeenCalledWith({
			baseURL: FLUENCE_DEFAULT_BASE_URL,
			apiKey: "fl-test-key",
			defaultHeaders: {
				"HTTP-Referer": "https://github.com/RooVetGit/Roo-Cline",
				"X-Title": "Roo Code",
				"User-Agent": `RooCode/${Package.version}`,
			},
		})
	})

	it("uses fallback apiKey when fluenceApiKey is omitted", () => {
		new FluenceHandler({})

		expect(OpenAI).toHaveBeenCalledWith(
			expect.objectContaining({
				baseURL: FLUENCE_DEFAULT_BASE_URL,
				apiKey: "not-provided",
			}),
		)
	})

	describe("fetchModel and getModel", () => {
		it("returns fetched model metadata when configured", async () => {
			const handler = new FluenceHandler(mockOptions)
			const result = await handler.fetchModel()

			expect(result).toMatchObject({
				id: "anthropic/claude-sonnet-4.6",
				info: {
					maxTokens: 128_000,
					contextWindow: 1_000_000,
					supportsPromptCache: true,
					supportsReasoningEffort: true,
					inputPrice: 1.6668,
					outputPrice: 8.334,
					cacheWritesPrice: 2.0835,
					cacheReadsPrice: 0.16668,
				},
			})
		})

		it("falls back to default model id and info when options are omitted", async () => {
			const handler = new FluenceHandler({})
			const result = await handler.fetchModel()

			expect(result.id).toBe(fluenceDefaultModelId)
			expect(result.info.contextWindow).toBe(1_000_000)
		})

		it("applies router tool preferences for OpenAI models", async () => {
			const handler = new FluenceHandler({
				fluenceApiKey: "fl-test-key",
				fluenceModelId: "openai/gpt-5.4",
			})
			const result = await handler.fetchModel()

			expect(result.info.includedTools).toContain("apply_patch")
			expect(result.info.excludedTools).toEqual(expect.arrayContaining(["apply_diff", "write_to_file"]))
		})
	})

	describe("createMessage", () => {
		it("streams text, reasoning_content, and usage with calculated cost", async () => {
			const handler = new FluenceHandler({
				...mockOptions,
				enableReasoningEffort: true,
				reasoningEffort: "high",
			})

			const mockStream = {
				async *[Symbol.asyncIterator]() {
					yield {
						id: "chatcmpl-1",
						choices: [{ delta: { reasoning_content: "Thinking through the problem..." } }],
					}
					yield {
						id: "chatcmpl-1",
						choices: [{ delta: { content: "Final answer." } }],
					}
					yield {
						id: "chatcmpl-1",
						choices: [{ delta: {} }],
						usage: {
							prompt_tokens: 1_000,
							completion_tokens: 500,
							cache_creation_input_tokens: 200,
							prompt_tokens_details: {
								cached_tokens: 300,
							},
							completion_tokens_details: {
								reasoning_tokens: 150,
							},
						},
					}
				},
			}

			mockCreate.mockResolvedValue(mockStream)

			const messages: Anthropic.Messages.MessageParam[] = [{ role: "user", content: "Hello" }]
			const chunks = []

			for await (const chunk of handler.createMessage("You are helpful.", messages)) {
				chunks.push(chunk)
			}

			expect(chunks).toHaveLength(3)
			expect(chunks[0]).toEqual({ type: "reasoning", text: "Thinking through the problem..." })
			expect(chunks[1]).toEqual({ type: "text", text: "Final answer." })
			expect(chunks[2]).toEqual({
				type: "usage",
				inputTokens: 1_000,
				outputTokens: 500,
				cacheWriteTokens: 200,
				cacheReadTokens: 300,
				reasoningTokens: 150,
				totalCost: expect.any(Number),
			})

			// Verify cost math:
			// nonCachedInput = 1000 - 200 - 300 = 500 -> 500/1e6 * 1.6668 = 0.0008334
			// cacheWrite = 200/1e6 * 2.0835 = 0.0004167
			// cacheRead = 300/1e6 * 0.16668 = 0.000050004
			// output = 500/1e6 * 8.334 = 0.004167
			// total = 0.005467104
			expect((chunks[2] as any).totalCost).toBeCloseTo(0.005467104, 8)

			// Verify reasoning_effort and Anthropic prompt caching breakpoints were passed
			expect(mockCreate).toHaveBeenCalledWith(
				expect.objectContaining({
					model: "anthropic/claude-sonnet-4.6",
					reasoning_effort: "high",
					stream: true,
					stream_options: { include_usage: true },
					messages: [
						{
							role: "system",
							content: [
								{
									type: "text",
									text: "You are helpful.",
									cache_control: { type: "ephemeral" },
								},
							],
						},
						{
							role: "user",
							content: [
								{
									type: "text",
									text: "Hello",
									cache_control: { type: "ephemeral" },
								},
							],
						},
					],
				}),
			)
		})

		it("does not inject Anthropic cache_control breakpoints for non-Anthropic models", async () => {
			const handler = new FluenceHandler({
				fluenceApiKey: "fl-test-key",
				fluenceModelId: "openai/gpt-5.4",
			})

			mockCreate.mockResolvedValue({
				async *[Symbol.asyncIterator]() {
					yield { id: "chatcmpl-2", choices: [{ delta: { content: "ok" } }] }
				},
			})

			const chunks = []
			for await (const chunk of handler.createMessage("System", [{ role: "user", content: "Hi" }])) {
				chunks.push(chunk)
			}

			expect(mockCreate).toHaveBeenCalledWith(
				expect.objectContaining({
					model: "openai/gpt-5.4",
					messages: [
						{ role: "system", content: "System" },
						{ role: "user", content: "Hi" },
					],
				}),
			)
		})

		it("streams native tool_call_partial chunks and passes tools metadata", async () => {
			const mockTools: OpenAI.Chat.ChatCompletionTool[] = [
				{
					type: "function",
					function: {
						name: "read_file",
						description: "Read a file",
						parameters: {
							type: "object",
							properties: { path: { type: "string" } },
							required: ["path"],
						},
					},
				},
			]

			mockCreate.mockResolvedValue({
				async *[Symbol.asyncIterator]() {
					yield {
						id: "chatcmpl-3",
						choices: [
							{
								delta: {
									tool_calls: [
										{
											index: 0,
											id: "call_abc",
											function: { name: "read_file", arguments: '{"path":"README.md"}' },
										},
									],
								},
							},
						],
					}
				},
			})

			const handler = new FluenceHandler(mockOptions)
			const metadata: ApiHandlerCreateMessageMetadata = {
				taskId: "task-1",
				tools: mockTools,
				tool_choice: "auto",
			}

			const chunks = []
			for await (const chunk of handler.createMessage(
				"Sys",
				[{ role: "user", content: "Read README" }],
				metadata,
			)) {
				chunks.push(chunk)
			}

			expect(chunks).toEqual([
				{
					type: "tool_call_partial",
					index: 0,
					id: "call_abc",
					name: "read_file",
					arguments: '{"path":"README.md"}',
				},
			])

			expect(mockCreate).toHaveBeenCalledWith(
				expect.objectContaining({
					tools: expect.arrayContaining([
						expect.objectContaining({
							type: "function",
							function: expect.objectContaining({ name: "read_file" }),
						}),
					]),
					tool_choice: "auto",
					parallel_tool_calls: true,
				}),
			)
		})

		it("prefers usage.cost when reported directly by the API", async () => {
			mockCreate.mockResolvedValue({
				async *[Symbol.asyncIterator]() {
					yield {
						id: "chatcmpl-4",
						choices: [],
						usage: {
							prompt_tokens: 100,
							completion_tokens: 50,
							cost: 0.00123,
						},
					}
				},
			})

			const handler = new FluenceHandler(mockOptions)
			const chunks = []
			for await (const chunk of handler.createMessage("Sys", [{ role: "user", content: "Hi" }])) {
				chunks.push(chunk)
			}

			expect(chunks[0]).toMatchObject({
				type: "usage",
				totalCost: 0.00123,
			})
		})

		it("handles trailing usage-only chunks with empty or undefined choices", async () => {
			mockCreate.mockResolvedValue({
				async *[Symbol.asyncIterator]() {
					yield { id: "chatcmpl-5", choices: [{ delta: { content: "hi" } }] }
					yield { id: "chatcmpl-5", choices: [] }
					yield {
						id: "chatcmpl-5",
						usage: { prompt_tokens: 10, completion_tokens: 5 },
					}
				},
			})

			const handler = new FluenceHandler(mockOptions)
			const chunks = []
			for await (const chunk of handler.createMessage("Sys", [{ role: "user", content: "Hi" }])) {
				chunks.push(chunk)
			}

			expect(chunks).toHaveLength(2)
			expect(chunks[0]).toEqual({ type: "text", text: "hi" })
			expect(chunks[1]).toMatchObject({ type: "usage", inputTokens: 10, outputTokens: 5 })
		})

		it("passes through 'none' and 'xhigh' reasoning_effort values", async () => {
			mockCreate.mockResolvedValue({
				async *[Symbol.asyncIterator]() {
					yield { id: "chatcmpl-6", choices: [{ delta: { content: "ok" } }] }
				},
			})

			for (const effort of ["none", "xhigh"] as const) {
				mockCreate.mockClear()
				const handler = new FluenceHandler({
					...mockOptions,
					enableReasoningEffort: true,
					reasoningEffort: effort,
				})
				for await (const _chunk of handler.createMessage("Sys", [{ role: "user", content: "Hi" }])) {
					// consume
				}
				expect(mockCreate).toHaveBeenCalledWith(
					expect.objectContaining({
						reasoning_effort: effort,
					}),
				)
			}
		})

		it("omits temperature by default, sends it when explicitly set, and strips it for o1/o3/o4 reasoning models", async () => {
			mockCreate.mockResolvedValue({
				async *[Symbol.asyncIterator]() {
					yield { id: "chatcmpl-7", choices: [{ delta: { content: "ok" } }] }
				},
			})

			// 1. Default (modelTemperature unset): temperature omitted
			const defaultHandler = new FluenceHandler(mockOptions)
			for await (const _chunk of defaultHandler.createMessage("Sys", [{ role: "user", content: "Hi" }])) {
				// consume
			}
			expect(mockCreate.mock.calls[0][0]).not.toHaveProperty("temperature")

			// 2. Explicit modelTemperature on standard model: temperature sent
			mockCreate.mockClear()
			const customTempHandler = new FluenceHandler({ ...mockOptions, modelTemperature: 0.7 })
			for await (const _chunk of customTempHandler.createMessage("Sys", [{ role: "user", content: "Hi" }])) {
				// consume
			}
			expect(mockCreate.mock.calls[0][0]).toHaveProperty("temperature", 0.7)

			// 3. Explicit modelTemperature on o3-mini / o4-mini: temperature stripped
			for (const reasoningModel of ["openai/o3-mini", "openai/o4-mini"]) {
				mockCreate.mockClear()
				const reasoningHandler = new FluenceHandler({
					fluenceApiKey: "fl-test-key",
					fluenceModelId: reasoningModel,
					modelTemperature: 0.5,
				})
				for await (const _chunk of reasoningHandler.createMessage("Sys", [{ role: "user", content: "Hi" }])) {
					// consume
				}
				expect(mockCreate.mock.calls[0][0]).not.toHaveProperty("temperature")
			}
		})

		it("handles API errors cleanly", async () => {
			const handler = new FluenceHandler(mockOptions)
			mockCreate.mockRejectedValue(new Error("Fluence upstream failure"))

			const generator = handler.createMessage("Sys", [])
			await expect(generator.next()).rejects.toThrow("Fluence upstream failure")
		})
	})

	describe("completePrompt", () => {
		it("returns completion text without sending temperature unless configured", async () => {
			const handler = new FluenceHandler(mockOptions)
			mockCreate.mockResolvedValue({
				choices: [{ message: { content: "completed text" } }],
			})

			const result = await handler.completePrompt("Summarize this")

			expect(result).toBe("completed text")
			expect(mockCreate).toHaveBeenCalledWith(
				expect.objectContaining({
					model: "anthropic/claude-sonnet-4.6",
					messages: [{ role: "user", content: "Summarize this" }],
				}),
			)
			expect(mockCreate.mock.calls[0][0]).not.toHaveProperty("temperature")
		})

		it("omits temperature in completePrompt for o3-mini even when modelTemperature is configured", async () => {
			const handler = new FluenceHandler({
				fluenceApiKey: "fl-test-key",
				fluenceModelId: "openai/o3-mini",
				modelTemperature: 0.4,
			})
			mockCreate.mockResolvedValue({
				choices: [{ message: { content: "ok" } }],
			})

			await handler.completePrompt("Test")
			expect(mockCreate.mock.calls[0][0]).not.toHaveProperty("temperature")
		})

		it("handles completion errors", async () => {
			const handler = new FluenceHandler(mockOptions)
			mockCreate.mockRejectedValue(new Error("Completion error"))

			await expect(handler.completePrompt("Summarize this")).rejects.toThrow("Completion error")
		})
	})
})

// npx vitest run src/api/providers/fetchers/__tests__/fluence.spec.ts

import axios from "axios"

import { FLUENCE_DEFAULT_BASE_URL } from "@roo-code/types"

import { getFluenceModels, inferFluenceSupportsImages, parseFluenceModel, parseFluencePrice } from "../fluence"

vitest.mock("axios")
const mockedAxios = axios as any

describe("Fluence Model Fetcher", () => {
	beforeEach(() => {
		vitest.clearAllMocks()
	})

	describe("parseFluencePrice", () => {
		it("parses USD per 1M token decimal strings without rescaling", () => {
			expect(parseFluencePrice("1.666800000")).toBe(1.6668)
			expect(parseFluencePrice("8.334000000")).toBe(8.334)
			expect(parseFluencePrice("0.166680000")).toBe(0.16668)
			expect(parseFluencePrice("0")).toBe(0)
			expect(parseFluencePrice(2.5)).toBe(2.5)
		})

		it("returns undefined for empty or invalid prices", () => {
			expect(parseFluencePrice(undefined)).toBeUndefined()
			expect(parseFluencePrice("")).toBeUndefined()
			expect(parseFluencePrice("not-a-number")).toBeUndefined()
			expect(parseFluencePrice("-1")).toBeUndefined()
		})
	})

	describe("parseFluenceModel", () => {
		it("maps protocol_limits, pricing, reasoning, and prompt caching flags accurately", () => {
			const model = parseFluenceModel({
				id: "anthropic/claude-sonnet-4.6",
				name: "Anthropic: Claude Sonnet 4.6",
				context_length: 200_000,
				max_output_tokens: 64_000,
				protocol_limits: {
					"chat/completions": {
						context_length: 1_000_000,
						max_output_tokens: 128_000,
					},
				},
				protocols: ["chat/completions", "responses", "messages"],
				pricing: {
					input: "1.666800000",
					output: "8.334000000",
					cache_read: "0.166680000",
					cache_write: "2.083500000",
				},
				tools: true,
				reasoning: true,
			})

			expect(model).toEqual({
				maxTokens: 128_000,
				contextWindow: 1_000_000,
				supportsImages: true,
				supportsPromptCache: true,
				supportsReasoningEffort: true,
				inputPrice: 1.6668,
				outputPrice: 8.334,
				cacheWritesPrice: 2.0835,
				cacheReadsPrice: 0.16668,
				description: "Anthropic: Claude Sonnet 4.6",
			})
		})

		it("falls back to top-level context_length and max_output_tokens when protocol_limits is absent", () => {
			const model = parseFluenceModel({
				id: "deepseek/deepseek-r1",
				name: "DeepSeek: R1",
				context_length: 64_000,
				max_output_tokens: 16_000,
				pricing: {
					input: "0.820621200",
					output: "2.813558400",
					cache_read: "0.820621200",
					cache_write: "0.820621200",
				},
				tools: true,
				reasoning: true,
			})

			expect(model).toEqual({
				maxTokens: 16_000,
				contextWindow: 64_000,
				supportsImages: false,
				supportsPromptCache: false,
				supportsReasoningEffort: true,
				inputPrice: 0.8206212,
				outputPrice: 2.8135584,
				cacheWritesPrice: 0.8206212,
				cacheReadsPrice: 0.8206212,
				description: "DeepSeek: R1",
			})
		})

		it("omits supportsReasoningEffort when reasoning is false", () => {
			const model = parseFluenceModel({
				id: "openai/gpt-4.1",
				name: "OpenAI: GPT-4.1",
				context_length: 1_047_576,
				max_output_tokens: 32_768,
				pricing: {
					input: "1.1112",
					output: "4.4448",
					cache_read: "0.2778",
					cache_write: "1.1112",
				},
				tools: true,
				reasoning: false,
			})

			expect(model?.supportsReasoningEffort).toBeUndefined()
			expect(model?.supportsPromptCache).toBe(true)
		})

		it("filters out models that do not support chat/completions", () => {
			const model = parseFluenceModel({
				id: "cloudflare/clairic",
				name: "Cloudflare: Clairic",
				context_length: 32_768,
				max_output_tokens: 4_096,
				protocols: ["responses"],
				tools: true,
			})

			expect(model).toBeNull()
		})

		it("filters out models where tools is explicitly false", () => {
			const model = parseFluenceModel({
				id: "meta-llama/llama-guard-4-12b",
				name: "Meta: Llama Guard 4 12B",
				context_length: 131_072,
				max_output_tokens: 4_096,
				protocols: ["chat/completions"],
				tools: false,
			})

			expect(model).toBeNull()
		})

		it("infers supportsImages for known vision-capable families and keeps text-only models false", () => {
			const visionModels = [
				"anthropic/claude-sonnet-4.6",
				"~anthropic/claude-sonnet-latest",
				"google/gemini-3.1-pro-preview",
				"openai/gpt-4o",
				"openai/gpt-4.1",
				"openai/gpt-5.4",
				"openai/gpt-6",
				"x-ai/grok-4",
				"moonshotai/kimi-k2.5",
				"moonshotai/kimi-k3",
				"qwen/qwen2.5-vl-72b-instruct",
				"deepseek/deepseek-v4-flash-vision-exp",
				"meta-llama/llama-4-maverick",
				"meta/muse-1",
				"z-ai/glm-4.6v",
				"z-ai/glm-5v",
				"stepfun/step-3",
				"mistralai/pixtral-large-2502",
			]

			for (const id of visionModels) {
				expect(inferFluenceSupportsImages(id), `expected vision=true for ${id}`).toBe(true)
			}

			const textOnlyModels = [
				"deepseek/deepseek-v3.2",
				"deepseek/deepseek-r1",
				"qwen/qwen3-coder",
				"openai/gpt-oss-120b",
				"meta-llama/llama-3.3-70b-instruct",
				"nvidia/nemotron-3-nano",
			]

			for (const id of textOnlyModels) {
				expect(inferFluenceSupportsImages(id), `expected vision=false for ${id}`).toBe(false)
			}
		})

		it("honors explicit supports_vision, vision, and input_modalities over family inference", () => {
			const explicitFalse = parseFluenceModel({
				id: "anthropic/claude-sonnet-4.6",
				context_length: 200_000,
				max_output_tokens: 16_000,
				supports_vision: false,
				tools: true,
			})
			expect(explicitFalse?.supportsImages).toBe(false)

			const explicitTrue = parseFluenceModel({
				id: "deepseek/deepseek-v3.2",
				context_length: 163_840,
				max_output_tokens: 65_536,
				vision: true,
				tools: true,
			})
			expect(explicitTrue?.supportsImages).toBe(true)

			const explicitModalities = parseFluenceModel({
				id: "qwen/qwen3-coder",
				context_length: 131_072,
				max_output_tokens: 16_384,
				input_modalities: ["text", "image"],
				tools: true,
			})
			expect(explicitModalities?.supportsImages).toBe(true)
		})
	})

	describe("getFluenceModels", () => {
		const mockApiResponse = {
			data: {
				object: "list",
				data: [
					{
						id: "anthropic/claude-sonnet-4.6",
						name: "Anthropic: Claude Sonnet 4.6",
						context_length: 1_000_000,
						max_output_tokens: 128_000,
						protocol_limits: {
							"chat/completions": {
								context_length: 1_000_000,
								max_output_tokens: 128_000,
							},
						},
						protocols: ["chat/completions", "responses", "messages"],
						pricing: {
							input: "1.666800000",
							output: "8.334000000",
							cache_read: "0.166680000",
							cache_write: "2.083500000",
						},
						tools: true,
						reasoning: true,
					},
					{
						id: "meta-llama/llama-guard-4-12b",
						name: "Meta: Llama Guard 4 12B",
						context_length: 131_072,
						max_output_tokens: 4_096,
						protocols: ["chat/completions"],
						pricing: {
							input: "0.10",
							output: "0.10",
							cache_read: "0.10",
							cache_write: "0.10",
						},
						tools: false,
						reasoning: false,
					},
					{
						id: "cloudflare/clairic",
						name: "Cloudflare: Clairic",
						context_length: 32_768,
						max_output_tokens: 4_096,
						protocols: ["responses"],
						tools: true,
						reasoning: false,
					},
				],
			},
		}

		it("fetches models keyless without Authorization header", async () => {
			mockedAxios.get.mockResolvedValueOnce(mockApiResponse)

			const models = await getFluenceModels()

			expect(mockedAxios.get).toHaveBeenCalledWith(`${FLUENCE_DEFAULT_BASE_URL}/models`, {
				headers: expect.not.objectContaining({
					Authorization: expect.anything(),
				}),
			})
			expect(Object.keys(models)).toEqual(["anthropic/claude-sonnet-4.6"])
			expect(models["anthropic/claude-sonnet-4.6"]).toMatchObject({
				contextWindow: 1_000_000,
				maxTokens: 128_000,
				inputPrice: 1.6668,
				outputPrice: 8.334,
				cacheReadsPrice: 0.16668,
				cacheWritesPrice: 2.0835,
				supportsPromptCache: true,
				supportsReasoningEffort: true,
			})
		})

		it("sends Authorization Bearer header when apiKey is provided", async () => {
			mockedAxios.get.mockResolvedValueOnce(mockApiResponse)

			await getFluenceModels("fl-test-key")

			expect(mockedAxios.get).toHaveBeenCalledWith(`${FLUENCE_DEFAULT_BASE_URL}/models`, {
				headers: expect.objectContaining({
					Authorization: "Bearer fl-test-key",
				}),
			})
		})

		it("handles network errors gracefully by returning an empty record", async () => {
			const consoleErrorSpy = vitest.spyOn(console, "error").mockImplementation(() => {})
			mockedAxios.get.mockRejectedValueOnce(new Error("Network error"))

			const models = await getFluenceModels()

			expect(models).toEqual({})
			expect(consoleErrorSpy).toHaveBeenCalledWith(expect.stringContaining("Error fetching Fluence models"))
			consoleErrorSpy.mockRestore()
		})

		it("handles malformed payloads gracefully", async () => {
			const consoleErrorSpy = vitest.spyOn(console, "error").mockImplementation(() => {})
			mockedAxios.get.mockResolvedValueOnce({ data: { data: "not-an-array" } })

			const models = await getFluenceModels()

			expect(models).toEqual({})
			expect(consoleErrorSpy).toHaveBeenCalled()
			consoleErrorSpy.mockRestore()
		})
	})
})

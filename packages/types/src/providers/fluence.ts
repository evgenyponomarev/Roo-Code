import type { ModelInfo } from "../model.js"

// Fluence
// https://inference.fluence.cloud/docs
export const FLUENCE_DEFAULT_BASE_URL = "https://api.fluence.cloud/v1"
export const fluenceDefaultModelId = "anthropic/claude-sonnet-4.6"

export const fluenceDefaultModelInfo: ModelInfo = {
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
}

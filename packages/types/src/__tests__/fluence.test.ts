import {
	FLUENCE_DEFAULT_BASE_URL,
	MODELS_BY_PROVIDER,
	SECRET_STATE_KEYS,
	dynamicProviders,
	fluenceDefaultModelId,
	fluenceDefaultModelInfo,
	getModelId,
	getProviderDefaultModelId,
	isDynamicProvider,
	isProviderName,
	isSecretStateKey,
	modelIdKeysByProvider,
	providerSettingsSchemaDiscriminated,
} from "../index.js"

describe("Fluence provider types", () => {
	it("registers fluence as a dynamic provider", () => {
		expect(dynamicProviders).toContain("fluence")
		expect(isDynamicProvider("fluence")).toBe(true)
		expect(isProviderName("fluence")).toBe(true)
		expect(MODELS_BY_PROVIDER.fluence).toEqual({
			id: "fluence",
			label: "Fluence",
			models: [],
		})
	})

	it("stores fluenceApiKey in secret state and maps fluenceModelId", () => {
		expect(SECRET_STATE_KEYS).toContain("fluenceApiKey")
		expect(isSecretStateKey("fluenceApiKey")).toBe(true)
		expect(modelIdKeysByProvider.fluence).toBe("fluenceModelId")
		expect(getModelId({ apiProvider: "fluence", fluenceModelId: "openai/gpt-5.4" })).toBe("openai/gpt-5.4")
	})

	it("returns default model id and valid default model info", () => {
		expect(FLUENCE_DEFAULT_BASE_URL).toBe("https://api.fluence.cloud/v1")
		expect(getProviderDefaultModelId("fluence")).toBe(fluenceDefaultModelId)
		expect(fluenceDefaultModelInfo.contextWindow).toBeGreaterThan(0)
		expect(fluenceDefaultModelInfo.supportsImages).toBe(true)
		expect(fluenceDefaultModelInfo.supportsPromptCache).toBe(true)
	})

	it("validates fluence provider settings via discriminated schema", () => {
		const parsed = providerSettingsSchemaDiscriminated.safeParse({
			apiProvider: "fluence",
			fluenceApiKey: "fl-secret",
			fluenceModelId: "anthropic/claude-sonnet-4.6",
		})
		expect(parsed.success).toBe(true)
	})
})

import { fireEvent, render, screen } from "@testing-library/react"
import type { OrganizationAllowList, ProviderSettings, RouterModels } from "@roo-code/types"

import { Fluence } from "../Fluence"

const mockPostMessage = vi.fn()

vi.mock("@src/utils/vscode", () => ({
	vscode: {
		postMessage: (...args: unknown[]) => mockPostMessage(...args),
	},
}))

vi.mock("@vscode/webview-ui-toolkit/react", () => ({
	VSCodeTextField: ({ children, value, onInput, type, placeholder }: any) => (
		<div>
			{children}
			<input type={type} value={value} placeholder={placeholder} onChange={(e) => onInput(e)} />
		</div>
	),
}))

vi.mock("@src/i18n/TranslationContext", () => ({
	useAppTranslation: () => ({ t: (key: string) => key }),
}))

vi.mock("@src/components/common/VSCodeButtonLink", () => ({
	VSCodeButtonLink: ({ children, href }: any) => <a href={href}>{children}</a>,
}))

vi.mock("../../ModelPicker", () => ({
	ModelPicker: ({ serviceName, serviceUrl, modelIdKey, defaultModelId }: any) => (
		<div
			data-testid="mock-model-picker"
			data-service-name={serviceName}
			data-service-url={serviceUrl}
			data-model-id-key={modelIdKey}
			data-default-model-id={defaultModelId}
		/>
	),
}))

describe("Fluence", () => {
	const allowAllOrg: OrganizationAllowList = { allowAll: true, providers: {} }
	const mockSetApiConfigurationField = vi.fn()

	beforeEach(() => {
		vi.clearAllMocks()
	})

	it("renders API key input, Get API Key link, Refresh Models button, and ModelPicker", () => {
		const apiConfiguration: ProviderSettings = {
			apiProvider: "fluence",
			fluenceApiKey: "",
		}

		render(
			<Fluence
				apiConfiguration={apiConfiguration}
				setApiConfigurationField={mockSetApiConfigurationField}
				organizationAllowList={allowAllOrg}
			/>,
		)

		const link = screen.getByRole("link", { name: "settings:providers.getFluenceApiKey" })
		expect(link).toHaveAttribute("href", "https://inference.fluence.cloud/app/keys")

		const picker = screen.getByTestId("mock-model-picker")
		expect(picker).toHaveAttribute("data-service-name", "Fluence")
		expect(picker).toHaveAttribute("data-service-url", "https://inference.fluence.cloud/docs")
		expect(picker).toHaveAttribute("data-model-id-key", "fluenceModelId")
	})

	it("hides Get API Key link when fluenceApiKey is set and updates field on input", () => {
		const apiConfiguration: ProviderSettings = {
			apiProvider: "fluence",
			fluenceApiKey: "fl-existing",
		}

		render(
			<Fluence
				apiConfiguration={apiConfiguration}
				setApiConfigurationField={mockSetApiConfigurationField}
				organizationAllowList={allowAllOrg}
			/>,
		)

		expect(screen.queryByRole("link", { name: "settings:providers.getFluenceApiKey" })).not.toBeInTheDocument()

		const input = screen.getByPlaceholderText("settings:placeholders.apiKey")
		fireEvent.change(input, { target: { value: "fl-updated" } })
		expect(mockSetApiConfigurationField).toHaveBeenCalledWith("fluenceApiKey", "fl-updated")
	})

	it("posts refresh request when clicking Refresh Models", () => {
		const apiConfiguration: ProviderSettings = {
			apiProvider: "fluence",
		}
		const routerModels = { fluence: {} } as RouterModels

		render(
			<Fluence
				apiConfiguration={apiConfiguration}
				setApiConfigurationField={mockSetApiConfigurationField}
				routerModels={routerModels}
				organizationAllowList={allowAllOrg}
			/>,
		)

		fireEvent.click(screen.getByRole("button"))
		expect(mockPostMessage).toHaveBeenCalledWith({
			type: "requestRouterModels",
			values: { provider: "fluence", refresh: true },
		})
	})
})

"""Typed pipeline failures raised when a required tool cannot finish its stage."""


class PipelineToolError(RuntimeError):
    """A required external tool failed, so the scan must stop.

    Credo never substitutes synthetic media, placeholder audio or a transcript
    invented from metadata for a failed tool: that would produce a confident
    report about content the pipeline never actually analysed. Instead the error
    propagates to the job manager, which shows the real cause in the UI.
    """

    def __init__(self, tool: str, message: str, *, stage: str | None = None) -> None:
        self.tool = tool
        self.stage = stage
        self.detail = message
        prefix = f"{tool} failed"
        if stage:
            prefix = f"{tool} failed during {stage}"
        super().__init__(f"{prefix}: {message}")

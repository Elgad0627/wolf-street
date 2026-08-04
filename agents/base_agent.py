from loguru import logger

class BaseAgent:
    """Common base: named agents with a uniform report envelope.
    Analyst agents implement analyze(data); execution agents may not."""

    def __init__(self, name):
        self.name = name
        logger.info(f"Initializing {self.name} agent")

    def report(self, analysis_result):
        """Format the analysis result for the desk."""
        return {
            "agent": self.name,
            "result": analysis_result
        }

"""
Chatbot Orchestrator
-------------------
- Pure business logic
- No FastAPI / UI imports
- Safe for Docker & workers
"""

from typing import Optional, Any

from agents.multiagent.public.multi_agent_public import app_public
from agents.multiagent.authority.multi_agent_authority import app_authority


class Chatbot:
    """
    Central orchestrator for public and authority chatbot flows.
    """

    # ------------------ Helpers ------------------

    def _extract_answer(self, result: Any) -> str:
        """
        Normalize outputs from LangGraph / LCEL.
        """

        if result is None:
            return "No response generated."

        if isinstance(result, dict):
            if "answer" in result:
                return result["answer"]

            if "messages" in result and result["messages"]:
                return result["messages"][-1].content

            for key in ("output", "response"):
                if key in result:
                    return result[key]

        if hasattr(result, "content"):
            return result.content

        return str(result)

    # ------------------ Public ------------------

    def ask_public(self, question: str) -> str:
        """
        Public, read-only chatbot.
        """

        if not question.strip():
            return "Please ask a valid question."

        try:
            result = app_public.invoke({
                "question": question.strip()
            })
            return self._extract_answer(result)

        except Exception as e:
            return f"Public chatbot error: {str(e)}"

    # ------------------ Authority ------------------

    def ask_authority(
        self,
        question: str,
        user_id: Optional[str],
        role: Optional[str],
    ) -> str:
        """
        Authority-only chatbot.
        """

        if role != "authority" or not user_id:
            return "Unauthorized access."

        if not question.strip():
            return "Please ask a valid question."

        try:
            result = app_authority.invoke({
                "question": question.strip(),
                "user_id": user_id,
                "role": role,
            })
            return self._extract_answer(result)

        except Exception as e:
            return f"Authority chatbot error: {str(e)}"

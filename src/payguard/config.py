from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    payguard_llm_mode: Literal["auto", "gemini", "mock"] = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embed_model: str = "gemini-embedding-001"
    payguard_db_path: str = "payguard.db"

    risk_step_up_threshold: float = 0.45
    risk_hold_threshold: float = 0.70
    risk_block_threshold: float = 0.88
    max_auto_allow_cents: int = 500_000  # $5,000.00 deterministic rule ceiling
    bandit_exploration_rate: float = 0.05

    def use_live_gemini(self) -> bool:
        """Return True when Gemini API calls should run instead of the offline mock."""
        if self.payguard_llm_mode == "mock":
            return False
        if self.payguard_llm_mode == "gemini":
            return bool(self.gemini_api_key.strip())
        return bool(self.gemini_api_key.strip())

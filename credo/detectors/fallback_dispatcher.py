"""Dynamic Fallback Dispatcher and Telemetry Coordinator for Forensic Models.

Supports both Sequential Waterfall (Priority Cascade) and Parallel Race
(Speculative Execution) fallback strategies.
"""

import concurrent.futures
import logging
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


class ModelExecutionTelemetry:
    """Execution telemetry captured for forensic tasks."""

    def __init__(
        self,
        task: str,
        executed_provider: str,
        executed_model: str,
        was_fallback: bool = False,
        fallback_reason: Optional[str] = None,
        latency_ms: float = 0.0,
    ):
        self.task = task
        self.executed_provider = executed_provider
        self.executed_model = executed_model
        self.was_fallback = was_fallback
        self.fallback_reason = fallback_reason
        self.latency_ms = round(latency_ms, 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task,
            "executed_provider": self.executed_provider,
            "executed_model": self.executed_model,
            "was_fallback": self.was_fallback,
            "fallback_reason": self.fallback_reason,
            "latency_ms": self.latency_ms,
        }


class FallbackDispatcher:
    """Coordinates Primary -> Fallback -> Safety Net executions across forensic tasks."""

    @staticmethod
    def execute_with_fallback(
        task_name: str,
        primary_fn: Callable[[], Any],
        primary_provider: str,
        primary_model: str,
        fallback_fn: Optional[Callable[[], Any]] = None,
        fallback_provider: Optional[str] = None,
        fallback_model: Optional[str] = None,
        safety_net_fn: Optional[Callable[[], Any]] = None,
        mode: str = "sequential",  # "sequential" or "parallel"
        timeout_seconds: float = 30.0,
    ) -> tuple[Any, ModelExecutionTelemetry]:
        """Executes primary callable; on failure, executes fallback; on failure, executes safety net."""
        start_t = time.perf_counter()

        # Parallel Execution Mode: Dispatch primary and fallback concurrently
        if mode == "parallel" and fallback_fn and fallback_provider:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
            try:
                f_prim = pool.submit(primary_fn)
                f_fall = pool.submit(fallback_fn)
                futures = {
                    f_prim: (primary_provider, primary_model, False),
                    f_fall: (fallback_provider, fallback_model or "default", True),
                }
                for fut in concurrent.futures.as_completed(futures, timeout=timeout_seconds):
                    try:
                        res = fut.result()
                        prov, mod, was_fb = futures[fut]
                        latency = (time.perf_counter() - start_t) * 1000
                        telemetry = ModelExecutionTelemetry(
                            task=task_name,
                            executed_provider=prov,
                            executed_model=mod,
                            was_fallback=was_fb,
                            latency_ms=latency,
                        )
                        return res, telemetry
                    except Exception as e_race:
                        logger.debug(f"[{task_name}] One runner in parallel race failed: {e_race}")
                        continue
            except Exception as e_all:
                logger.warning(f"[{task_name}] Parallel race failed ({e_all}); falling to safety net.")
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

        # Sequential Waterfall Mode
        # 1. Primary Attempt
        try:
            res = primary_fn()
            latency = (time.perf_counter() - start_t) * 1000
            telemetry = ModelExecutionTelemetry(
                task=task_name,
                executed_provider=primary_provider,
                executed_model=primary_model,
                was_fallback=False,
                latency_ms=latency,
            )
            return res, telemetry
        except Exception as e:
            reason = f"{type(e).__name__}: {e!s}"
            logger.warning(
                f"[{task_name}] Primary ({primary_provider}:{primary_model}) failed ({reason}). "
                "Attempting fallback..."
            )

        # 2. Fallback Attempt
        if fallback_fn and fallback_provider:
            start_fb = time.perf_counter()
            try:
                res = fallback_fn()
                latency = (time.perf_counter() - start_fb) * 1000
                telemetry = ModelExecutionTelemetry(
                    task=task_name,
                    executed_provider=fallback_provider,
                    executed_model=fallback_model or "default",
                    was_fallback=True,
                    fallback_reason=reason,
                    latency_ms=latency,
                )
                return res, telemetry
            except Exception as e_fb:
                fb_reason = f"{type(e_fb).__name__}: {e_fb!s}"
                logger.warning(
                    f"[{task_name}] Fallback ({fallback_provider}:{fallback_model}) also failed ({fb_reason}). "
                    "Reverting to safety net..."
                )

        # 3. Safety Net Attempt
        if safety_net_fn:
            res = safety_net_fn()
        else:
            res = {}

        latency = (time.perf_counter() - start_t) * 1000
        telemetry = ModelExecutionTelemetry(
            task=task_name,
            executed_provider="safety_net",
            executed_model="deterministic_rules",
            was_fallback=True,
            fallback_reason="all_models_failed",
            latency_ms=latency,
        )
        return res, telemetry

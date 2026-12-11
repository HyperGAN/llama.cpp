"""Read the searched serving alpha that a particle slider artifact records.

Mirrors particle_sliders.calibration (HyperGAN/particle-sliders core) without
importing it: an artifact counts as calibrated only when its metadata record
carries ``alpha_detail``. Older exports may hold a bare top-level ``alpha`` that
runtimes multiplied by hand; those stay legacy (raw strengths) and the
converters warn loudly.
"""

import json
import logging
import math

FORMAT = "alpha-calibration-v1"
CONFIRMATIONS = ("passed", "failed", "mixed", "not-run")

logger = logging.getLogger("particle_slider_calibration")


def searched_alpha(record):
    """Return ``(alpha, detail)`` for a calibrated record, or ``(None, None)`` for a legacy one."""
    detail = record.get("alpha_detail")
    if detail is None:
        return None, None
    alpha = record.get("alpha")
    if (not isinstance(detail, dict) or detail.get("format") != FORMAT
            or detail.get("confirmation") not in CONFIRMATIONS
            or isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("artifact has an invalid alpha calibration record")
    return float(alpha), detail


def write_calibration(writer, record, artifact, *, legacy_default):
    """Record the calibration in the sidecar; return the native default strength to write.

    Calibrated: ``particle_slider.alpha_searched`` (strengths become relative)
    plus the detail, and default_strength = alpha so binaries that predate the
    key still serve the searched dose when no strength flag is given.
    Legacy: no alpha_searched key, a loud warning, and ``legacy_default``.
    """
    alpha, detail = searched_alpha(record)
    if alpha is None:
        bar = "*" * 72
        logger.warning(bar)
        logger.warning("UNCALIBRATED PARTICLE SLIDER: %s records no searched alpha.", artifact)
        logger.warning("The sidecar serves raw strengths; 1.0 may be far from the fit's best.")
        logger.warning("Convert the published slider.safetensors, or stamp this one with")
        logger.warning("`python -m particle_sliders.calibration stamp` first.")
        logger.warning(bar)
        return legacy_default
    writer.add_float32("particle_slider.alpha_searched", alpha)
    writer.add_string("particle_slider.alpha_confirmation", detail["confirmation"])
    writer.add_string("particle_slider.alpha_detail", json.dumps(detail, sort_keys=True, separators=(",", ":")))
    logger.info("searched alpha %.5f (%s, confirmation %s): strength 1.0 serves it",
                alpha, detail.get("method"), detail["confirmation"])
    return alpha

"""Markdown and LaTeX tables."""

import numpy as np
from scipy.stats import beta as beta_dist


def binomial_upper_bound(successes, trials, confidence=0.95):
    """One-sided Clopper-Pearson upper bound on a binomial rate."""
    if trials <= 0:
        raise ValueError(f"trials must be positive, got {trials}")
    if not 0 <= successes <= trials:
        raise ValueError(
            f"successes must be in [0, trials], got successes={successes}, trials={trials}"
        )
    if successes == trials:
        return 1.0
    return float(beta_dist.ppf(confidence, successes + 1, trials - successes))


def format_table(headers, rows, output="md"):
    """Render `rows` as a Markdown table, or a LaTeX tabular when output is `latex`."""
    headers = [str(header) for header in headers]
    rows = [[str(cell) for cell in row] for row in rows]
    if output == "md":
        return _markdown(headers, rows)
    if output == "latex":
        return _latex(headers, rows)
    raise ValueError(f"output must be 'md' or 'latex', got {output!r}")


def _markdown(headers, rows):
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def _latex(headers, rows):
    def escape(text):
        return (
            text.replace("\\", "\\textbackslash{}")
            .replace("_", "\\_")
            .replace("%", "\\%")
            .replace("&", "\\&")
            .replace("#", "\\#")
        )

    spec = "l" * len(headers)
    lines = [
        f"\\begin{{tabular}}{{{spec}}}",
        "\\hline",
        " & ".join(escape(header) for header in headers) + " \\\\",
        "\\hline",
    ]
    lines.extend(" & ".join(escape(cell) for cell in row) + " \\\\" for row in rows)
    lines.extend(["\\hline", "\\end{tabular}"])
    return "\n".join(lines)


def format_float(value):
    """Scientific notation for rates, plain numbers otherwise."""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.3e}"
    return str(value)

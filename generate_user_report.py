# generate_user_report.py

import json
from pathlib import Path


def generate_user_report(report_path: str, user_id: str):
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    anomalies = [
        a for a in report.get("anomalies", [])
        if a.get("user_id") == user_id
    ]

    abstentions = [
        a for a in report.get("abstentions", [])
        if a.get("user_id") == user_id
    ]

    insights = [
        i for i in report.get("insights", [])
        if i.get("user_id") == user_id
    ]

    lines = []

    lines.append(f"# Behavioral Insight Report - {user_id}")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- Insights: {len(insights)}")
    lines.append(f"- Validated Anomalies: {len(anomalies)}")
    lines.append(f"- Abstentions: {len(abstentions)}")
    lines.append("")

    if anomalies:
        lines.append("## Validated Anomalies")
        lines.append("")

        anomalies = sorted(
            anomalies,
            key=lambda x: x.get("confidence", 0),
            reverse=True,
        )

        for idx, anomaly in enumerate(anomalies, start=1):

            lines.append(f"### {idx}. {anomaly['metric']} anomaly")
            lines.append("")
            lines.append(f"**Date:** {anomaly['timestamp']}")
            lines.append(f"**Confidence:** {anomaly['confidence']}")
            lines.append(
                f"**Confidence Band:** {anomaly['confidence_band']}"
            )
            lines.append("")

            lines.append("**Expected Behavior**")
            lines.append(
                anomaly.get("expected_behavior", "Not available")
            )
            lines.append("")

            lines.append("**Observed Behavior**")
            lines.append(
                anomaly.get("observed_behavior", "Not available")
            )
            lines.append("")

            lines.append("**Decision**")
            lines.append(anomaly["decision_state"])
            lines.append("")

            lines.append("**Explanation**")
            lines.append(
                anomaly.get("explanation", "Not available")
            )
            lines.append("")

            if anomaly.get("detector_outputs"):
                lines.append("**Detectors Fired**")

                for detector in anomaly["detector_outputs"]:
                    lines.append(
                        f"- {detector['detector_name']} "
                        f"(score={detector['score']:.3f})"
                    )

                lines.append("")

    if abstentions:
        lines.append("## Abstained Findings")
        lines.append("")

        for abstain in abstentions:

            lines.append(
                f"### {abstain['metric']} ({abstain['confidence']:.3f})"
            )
            lines.append("")

            lines.append("Reason:")
            lines.append(abstain["reason"])
            lines.append("")

            lines.append("Failed Checks:")

            for check in abstain["failed_checks"]:
                lines.append(f"- {check}")

            lines.append("")

    output_file = f"user_report_{user_id}.md"

    Path(output_file).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"Generated: {output_file}")


if __name__ == "__main__":
    generate_user_report(
        report_path="report.json",
        user_id="U1",
    )
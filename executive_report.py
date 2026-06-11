import json


def generate_executive_report(report_path: str, user_id: str):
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

    anomalies = sorted(
        anomalies,
        key=lambda x: x.get("confidence", 0),
        reverse=True,
    )

    lines = []

    lines.append(f"# Behavioral Insight Report - {user_id}")
    lines.append("")

    lines.append("## Executive Summary")
    lines.append("")

    lines.append(f"- Validated Anomalies: {len(anomalies)}")
    lines.append(f"- Abstentions: {len(abstentions)}")
    lines.append("")

    if anomalies:
        lines.append("## Top Findings")
        lines.append("")

        for idx, anomaly in enumerate(anomalies[:3], start=1):

            metric = anomaly["metric"]

            expected = anomaly.get("expected_behavior", "")
            observed = anomaly.get("observed_behavior", "")

            confidence = anomaly.get("confidence", 0)
            band = anomaly.get("confidence_band", "UNKNOWN")

            explanation = anomaly.get("explanation", "")

            lines.append(f"### Finding {idx}: {metric.replace('_', ' ').title()}")
            lines.append("")
            lines.append(f"**Date:** {anomaly['timestamp']}")
            lines.append("")
            lines.append(f"**Confidence:** {band} ({confidence:.2f})")
            lines.append("")
            lines.append("#### Expected Behavior")
            lines.append(expected)
            lines.append("")
            lines.append("#### Observed Behavior")
            lines.append(observed)
            lines.append("")
            lines.append("#### Interpretation")
            lines.append(
                f"The system identified this {metric.replace('_', ' ')} "
                f"observation as significantly different from the user's "
                f"normal behavioral baseline."
            )
            lines.append("")
            lines.append("#### Supporting Evidence")
            lines.append(explanation)
            lines.append("")
            lines.append("---")
            lines.append("")

    if abstentions:
        lines.append("## Why Some Findings Were Rejected")
        lines.append("")
        lines.append(
            "The system detected additional candidate anomalies "
            "but intentionally rejected them because the evidence "
            "was not strong enough."
        )
        lines.append("")

        failed_check_counts = {}

        for abstain in abstentions:
            for check in abstain.get("failed_checks", []):
                failed_check_counts[check] = (
                    failed_check_counts.get(check, 0) + 1
                )

        lines.append("Most common rejection reasons:")
        lines.append("")

        for reason, count in sorted(
            failed_check_counts.items(),
            key=lambda x: x[1],
            reverse=True,
        ):
            lines.append(f"- {reason}: {count} occurrences")

        lines.append("")
        lines.append(
            "Instead of making unsupported claims, "
            "the system produced ABSTENTIONS."
        )
        lines.append("")

    lines.append("## Overall Assessment")
    lines.append("")

    if anomalies:
        strongest = anomalies[0]

        lines.append(
            f"The strongest behavioral signal observed for {user_id} "
            f"was a {strongest['metric']} anomaly on "
            f"{strongest['timestamp']} with confidence "
            f"{strongest['confidence']:.2f}."
        )

        lines.append("")
        lines.append(
            "The system prioritizes reliability over quantity "
            "of findings. Candidate anomalies that do not meet "
            "validation and confidence requirements are rejected "
            "through the abstention mechanism."
        )

    output_file = f"user_report_{user_id}_executive.md"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Generated: {output_file}")


if __name__ == "__main__":
    generate_executive_report(
        report_path="report.json",
        user_id="U1",
    )
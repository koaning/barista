# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.19.7",
#     "pandas>=2.0.0",
# ]
# ///

import marimo

__generated_with = "0.19.7"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import marimo as mo
    import pandas as pd
    from pathlib import Path

    return Path, json, mo, pd


@app.cell
def _(Path, pd):
    train_df = pd.read_csv(Path("input/train.csv"))
    print(f"Loaded {len(train_df)} training examples")
    return (train_df,)


@app.cell
def _(json):
    def json_to_simplified(json_str: str) -> str:
        """Convert expected_json to bullet-point format.

        Example output:
        - Venti Drip Coffee – Extra Hot
        - 3 × Trenta Chai Latte – Caramel Drizzle, No Whip
        - 2 × Short Mocha
        """
        data = json.loads(json_str)
        lines = []
        for item in data["items"]:
            parts = []
            if item["quantity"] > 1:
                parts.append(f"{item['quantity']} ×")
            if item.get("size"):
                parts.append(item["size"])
            parts.append(item["name"])
            if item.get("modifiers"):
                parts.append("–")
                parts.append(", ".join(item["modifiers"]))
            lines.append("- " + " ".join(parts))
        return "\n".join(lines)

    return (json_to_simplified,)


@app.cell
def _(json_to_simplified, train_df):
    simplified_df = train_df.assign(
        simplified=train_df["expected_json"].apply(json_to_simplified)
    )
    print(f"Generated simplified text for {len(simplified_df)} examples")
    return (simplified_df,)


@app.cell
def _(mo, simplified_df):
    _samples = []
    for _, _row in simplified_df.head(5).iterrows():
        _samples.append(
            mo.vstack([
                mo.md(f"**Order:** _{_row['order'][:80]}..._"),
                mo.hstack([
                    mo.vstack([
                        mo.md("**Simplified:**"),
                        mo.md(f"```\n{_row['simplified']}\n```"),
                    ]),
                    mo.vstack([
                        mo.md("**JSON:**"),
                        mo.md(f"```json\n{_row['expected_json'][:200]}...\n```"),
                    ]),
                ]),
                mo.md("---"),
            ])
        )

    mo.vstack([mo.md("## Preview"), *_samples])
    return


@app.cell
def _(Path, mo, simplified_df):
    _output_path = Path("input/train_simplified.csv")
    simplified_df[["id", "order", "simplified", "expected_json"]].to_csv(_output_path, index=False)
    mo.callout(
        mo.md(f"Saved **{len(simplified_df)}** examples to `{_output_path}`"),
        kind="success",
    )
    return


if __name__ == "__main__":
    app.run()

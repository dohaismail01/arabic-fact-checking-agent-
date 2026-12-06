"""Assemble the percent-format sources in nb/ into Jupyter notebooks.
`# %% WRITEFILE path` markers become `%%writefile path` cells containing the current module source."""
import re
import sys

import nbformat as nbf


def parse(src):
    cells = []
    for block in re.split(r"(?m)^(?=# %%)", src):
        if not block.strip():
            continue
        header, _, body = block.partition("\n")
        if header.startswith("# %% [markdown]"):
            md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip("\n").splitlines())
            cells.append(nbf.v4.new_markdown_cell(md))
        elif header.startswith("# %% WRITEFILE"):
            path = header.split()[-1]
            cells.append(nbf.v4.new_code_cell(f"%%writefile {path}\n" + open(path).read().rstrip() + "\n"))
            if body.strip():
                cells.append(nbf.v4.new_code_cell(body.strip("\n")))
        else:
            if body.strip():
                cells.append(nbf.v4.new_code_cell(body.strip("\n")))
    return cells


def build(parts, out):
    nb = nbf.v4.new_notebook()
    for p in parts:
        nb.cells += parse(open(p).read())
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, out)
    print(out, len(nb.cells), "cells")


if __name__ == "__main__":
    parts = [f"nb/{p}.py" for p in ["p0_setup", "p1_data", "p2_claimdet", "p3_bert", "p4_models", "p5_verdict", "p6_retrieval",
                                     "p7_agent", "p8_eval_demo", "p9_conclusion"]]
    build(parts, "Arabic_Fact_Checking_Agent.ipynb")
    build(["nb/colab_upgrade.py"], "colab_upgrade_arabert_qwen_lora.ipynb")

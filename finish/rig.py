"""model.psd を psd2live に取り込み、自動リグを作って .psd2live に保存する（画面を使わない。エージェント用）。
python -m finish.rig <model.psd> <保存先.psd2live> [--port 23871] [--token T]"""
import argparse, sys
from pathlib import Path

from .__main__ import connect


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m finish.rig", description="model.psd から psd2live のモデルを作って保存する")
    ap.add_argument("psd", help="描き直し補助が作った model.psd")
    ap.add_argument("out", help="保存先（.psd2live）")
    ap.add_argument("--port", type=int, default=23871)
    ap.add_argument("--token", help="psd2live の MCP のアクセストークン（環境変数 P2L_TOKEN でも可）")
    a = ap.parse_args(argv)
    psd, out = Path(a.psd).resolve(), Path(a.out).resolve()
    if not psd.exists():
        print(f"PSD が見つかりません：{psd}")
        return 2
    p = connect(a.port, a.token)
    if p is None:
        return 2
    # "recommended" = the modifier set psd2live picks by default when a PSD is dropped on its window
    p.edit("project_import_psd", {"path": str(psd), "modifiers": "recommended", "discard_unsaved": True})
    out.parent.mkdir(parents=True, exist_ok=True)
    p.edit("project_save_as", {"path": str(out)})
    roles = sorted({l.get("role") for l in p.layers() if l.get("role")})
    print(f"保存しました：{out}")
    print("psd2live が見分けたパーツ：" + "、".join(roles))
    return 0


if __name__ == "__main__":
    sys.exit(main())

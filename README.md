Chrome Dino を強化学習で自動プレイするサンプル

セットアップと実行手順

1. 仮想環境を作成・有効化（PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. 依存をインストール

```powershell
pip install -r requirements.txt
```

3. `chromedriver.exe` をプロジェクトの `bin` に置き、PATH を更新済みであることを確認してください。

4. 学習を実行

```powershell
python src\train.py
```

ファイル
- [requirements.txt](requirements.txt)
- [src/env.py](src/env.py)
- [src/train.py](src/train.py)

注意
- ブラウザ自動操作が行われます。作業中は操作を避けてください。
- Chrome と chromedriver のバージョンを合わせてください。

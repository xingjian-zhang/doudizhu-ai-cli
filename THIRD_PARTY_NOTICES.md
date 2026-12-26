# Third-Party Notices and Attributions

`doudizhu-ai` bundles pretrained neural network checkpoints and adapts card-encoding, move-generation, and network-architecture definitions from the following open-source Dou Dizhu projects. We gratefully acknowledge their authors and contributors.

---

## 1. DouZero (`kwai/DouZero`)
- **Repository:** https://github.com/kwai/DouZero
- **License:** Apache License 2.0 (`Apache-2.0`)
- **Used in `doudizhu-ai`:**
  - Pretrained `DouZero-ADP` LSTM+MLP checkpoints bundled in `weights/adp/{landlord,landlord_down,landlord_up}.ckpt`.
  - Classic 14-type Dou Dizhu move generation, move detection, and move filtering rules (`doudizhu_ai/cards.py`, `cpp/endgame.cpp`).
  - `LandlordLstmModel`, `FarmerLstmModel`, and observation encoding conventions (`doudizhu_ai/models.py`).
- **Citation:** Daochen Zha, Jingru Xie, Wenye Ma, Sheng Zhang, Xiangru Lian, Xia Hu, Ji Liu. *"DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning."* ICML 2021.

---

## 2. Douzero_Resnet (`Vincentzyx/Douzero_Resnet`)
- **Repository:** https://github.com/Vincentzyx/Douzero_Resnet
- **Author:** Vincentzyx
- **Used in `doudizhu-ai`:**
  - `ResnetModel` (`BasicBlock` + 1D-ResNet value architecture) and `BidSLNet2` (`SLModel` 17-card supervised bidding evaluator) architecture definitions (`doudizhu_ai/models.py`).
  - Pretrained `SLModel` bidding weights (`weights/sl/bid_weights_new.pkl`) and ResNet baseline weights (`weights/resnet/{landlord,landlord_down,landlord_up}.ckpt`), redistributed via `RuBP17/AlphaDou`.

---

## 3. AlphaDou (`RuBP17/AlphaDou`)
- **Repository:** https://github.com/RuBP17/AlphaDou
- **License:** GNU General Public License v3.0 (`GPL-3.0`)
- **Used in `doudizhu-ai`:**
  - Bundled `DouZero_ResNet` baseline checkpoints (`weights/resnet/{landlord,landlord_down,landlord_up}.ckpt`) and `SLModel` checkpoint (`weights/sl/bid_weights_new.pkl`).
  - ResNet observation tensor layout (`_get_obs_resnet` feature encoding and `(position, action)` sequence formatting in `doudizhu_ai/models.py`).

---

## 4. arxiv-style (`kourgeorge/arxiv-style`)
- **Repository:** https://github.com/kourgeorge/arxiv-style
- **License:** MIT (`technical-report/License.txt`)
- **Used in `doudizhu-ai`:** LaTeX style and template files in `technical-report/`.

---

## License Note
Because this repository includes checkpoints and model/encoding conventions derived from `RuBP17/AlphaDou` (GPL-3.0) alongside `kwai/DouZero` (Apache-2.0) and `Vincentzyx/Douzero_Resnet`, please ensure any redistribution complies with the upstream license terms of each respective component (including GPL-3.0 copyleft requirements where applicable).

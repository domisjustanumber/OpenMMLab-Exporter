# 4Y72 — Checkpoints of the sizes of the more-models pass

**Status:** accepted, 2026-12-25 (user).

This entry does [ADR-00EC](00EC-scope-of-the-more-models-pass.md) item 3. The sizes from before keep their
sources: [ADR-T1VK](T1VK-source-of-yolox-person.md) and ADR-00EC item 11.

## Decision

1. **Checkpoints.** The exporter uses these files. `SIZES` of each family adapter gives the URL and the
   config.

   | Family | Size | Checkpoint | SHA-256 |
   |---|---|---|---|
   | `rtmpose-coco17-body7` | `t` | `rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.pth` | `026a1439c5695f74f2e6e744427fc8190b57d630923eb772c1e9b4409a036f2f` |
   | `rtmpose-coco17-body7` | `s` | `rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.pth` | `acd4a1efd8f01669cadd699ce0cceeebfc0f57a008074858e0d3063110c73c94` |
   | `rtmpose-coco17-body7` | `m-256` | `rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.pth` | `e48f03d0cfe1285ee8b6d3457ac3ce33a4594a92b080053ab1ec4a7e300975f2` |
   | `rtmpose-coco17-body7` | `l-256` | `rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.pth` | `4dba18fc4632f9a2abe11469c31b626311b7cc266170e21008d7c5bd2933e414` |
   | `rtmpose-coco17-body7` | `m-384` | `rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.pth` | `65e718c4ccb6af9b7b62168e2a63b6450a060192b3b04b5706d3c7b466245be3` |
   | `rtmpose-coco17-body7` | `l-384` | `rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.pth` | `3f5a14373b1937149765719f02a3033ad904782baf022e83559a077273e3c584` |
   | `rtmpose-coco17-body7` | `x` | `rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.pth` | `71d7b7e957646a52c504bdaff511dfa37813f99b7725378c5530ba6eeaaab200` |
   | `rtmpose-halpe26` | `t` | `rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192-6020f8a6_20230605.pth` | `6020f8a6746639c0144eb979df0be0baa707af428d0e20a2db8991cf7452e5d6` |
   | `rtmpose-halpe26` | `s` | `rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605.pth` | `7f1341650e9360d737dc7cb29193296625f2e93f9fba40850b13407b0d1e817c` |
   | `rtmpose-halpe26` | `m-256` | `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.pth` | `4d3e73ddd31222b7b0db36caeda396af1d7630c3b5a60451bdfa99a79e8dbb90` |
   | `rtmpose-halpe26` | `l-256` | `rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605.pth` | `2abb7558f5bf2e7684f8d1a44bc3a515af52bd60e3b91410aa9684947b5c2a80` |
   | `rtmpose-halpe26` | `m-384` | `rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605.pth` | `89e6428b38901b5003d0f753619e94d269999e1f5a922349f9068430387863f2` |
   | `rtmpose-halpe26` | `l-384` | `rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605.pth` | `734182ce2409ba84e96ea2a6361aedb0eb40722f7ab52bb69331c73477d6a650` |
   | `rtmpose-halpe26` | `x` | `rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.pth` | `7fb6e239601082a06ca8442feb7a9774b8d77a1c37911b2ad0f27c1e84be4d21` |
   | `rtmw-wholebody133` | `x-256` | `rtmw-x_simcc-cocktail14_pt-ucoco_270e-256x192-13a2546d_20231208.pth` | `13a2546d597895f58f98c77d701af936e0f808593b8f217517faba20abcc945a` |
   | `rtmw-wholebody133` | `x-384` | `rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth` | `f840f2044fe46cb3821b7cea86be83e1f6cba406ccd28f5475ac010412dcda95` |
   | `yolox-person` | `nano` | `yolox_nano_8xb8-300e_humanart-40f6f0d0.pth` | `40f6f0d0845b5e27c2235cbea7d47e585bac99147ebd627e4bf60295da361e7c` |
   | `yolox-person` | `tiny` | `yolox_tiny_8xb8-300e_humanart-6f3252f9.pth` | `6f3252f99ed04e36ff53ad080672e057a0737b12932f5abf656bc1f837fd094a` |
   | `yolox-person` | `s` | `yolox_s_8xb8-300e_humanart-3ef259a7.pth` | `3ef259a7eecc303c128b597822db4877952c262233f3e757614c8c87ab46ff0d` |
   | `yolox-person` | `l` | `yolox_l_8xb8-300e_humanart-ce1d7a62.pth` | `ce1d7a6206412626347e14c74a7bcd90aa0f82594e627c02622820ce8503464d` |
   | `yolox-person` | `x` | `yolox_x_8xb8-300e_humanart-a39d44ed.pth` | `a39d44ed1e9cfb429e675d85c400fdb2bdcb05ca411c6c7bee37297975735d30` |

2. **Load.** The export container loads each file with a strict load. No host code loads a checkpoint.

## Evidence

- The files were downloaded on 2026-12-25 from `https://download.openmmlab.com/mmpose/v1/projects/`, with
  the permission of the user. The first 8 digits of each SHA-256 equal the hash in the file name.

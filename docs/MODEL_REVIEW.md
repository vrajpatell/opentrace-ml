# Review of pretrained models and datasets

Reviewed on 2027-01-01 from each public card on Hugging Face. Nothing here is part of
OpenTrace ML, and none of it is downloaded by the library. Licences are as stated by the
publishers; this is not legal advice.

## Models

| Model | Size | Stated licence | Finding |
| --- | --- | --- | --- |
| [DeepParse multilingual](https://huggingface.co/deepparse/model2vec-multilingual-attention) | 63 MB, plus embeddings | MIT | **Tested, not added.** See below. |
| [OSMGraphCLIP-MS-L40](https://huggingface.co/d-michail/OSMGraphCLIP-MS-L40) | 110 MB | Apache-2.0 | **Wait.** Turns a coordinate into features for broad tasks such as land cover. Nothing shows that it helps with pins, doors or routes. Trying that needs labelled deliveries. |
| [HOTOSM DINOv3s buildings](https://huggingface.co/hotosm/dinov3s-buildings) | 894 MB; ONNX file 220 MB | CC-BY-4.0; backbone under Meta's own DINOv3 licence | **Use the next one instead.** The publisher reports 0.328 panoptic quality on test tiles. |
| [HOTOSM ConvNeXt buildings](https://huggingface.co/hotosm/dinov3-convnext-buidlings) | 259 MB; ONNX file 123 MB | As above | **Best candidate for an optional extra.** 0.485 on the same test, and it separates touching buildings. Needs 30 cm images that you may use, and a review of the backbone licence. |
| [World Roads](https://huggingface.co/keystats/world-roads-upernet-convnext-l) | 833 MB | CC-BY-4.0 and ODbL | **Not usable yet.** The card says there is no held-out test, and that some training images are licensed for non-commercial use or have no stated licence. |

Scores in this table are the publishers'. We have not repeated them.

## The address parser, measured

DeepParse 1.0.2 on four CPU threads. Each country has up to 400 addresses with a street and
a number from
[worldwide-addresses](https://huggingface.co/datasets/deepparse/worldwide-addresses), in
the form the model was trained on: no punctuation, and no county or country.

| Country | Words labelled correctly | Street and number both fully correct |
| --- | --- | --- |
| France | 93% | 69% |
| United Kingdom | 90% | 70% |
| Australia | 85% | 66% |
| Brazil | 84% | 58% |
| Indonesia | 80% | 63% |
| South Korea | 78% | 24% |
| New Zealand | 74% | 56% |
| United Arab Emirates | 67% | 30% |
| India | 66% | 25% |
| Nigeria | 66% | 38% |
| Saudi Arabia | 66% | 38% |
| Kenya | 62% | 30% |
| Thailand | 49% | 11% |

The card reports 98.59% of words on its own test split. These numbers do not contradict
it, because the samples differ. The first four rows use the dataset's small last files,
which hold many flats and floors. The other samples often lack a postal code, and then the
model tends to call the house number a postal code. Some labels in the data are also odd.
The card does not name its 20 training countries.

We also wrote 24 public addresses by hand, with normal punctuation, from 19 countries.
The built-in rules found the exact number and street in 20 and the model in 15. The sample
is small, and one author wrote both the rules and the addresses, so read it as "no gain
shown", not as a ranking. Two of the four misses were then fixed in the rules.

The model needed 2.3 GB of memory, a 2.5 GB installation and about 140 ms per address.
The rules need no installation. **It stays out.** It could return as an optional extra if
it beats the rules on real addresses that neither has seen.

## Datasets

| Dataset | Size | Stated licence | Finding |
| --- | --- | --- | --- |
| [worldwide-addresses](https://huggingface.co/datasets/deepparse/worldwide-addresses) | 20 GB, 240 countries | CC-BY-4.0 | Useful for training, but very uneven: Brazil has 2.9 GB, Kenya 0.3 MB and Nigeria 0.1 MB. It comes from libpostal, which drew on OpenStreetMap (ODbL). Clarify the licence before publishing a model trained on it. |
| [HOT building segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation) | 7 GB, 72,363 tiles | CC-BY-4.0 and ODbL | Good: split by project, so test areas are not seen in training. |
| [SpaceNet 3](https://huggingface.co/datasets/isp-uv-es/spacenet3-taco) | 9 GB, four cities | CC-BY-SA-4.0 | Roads in Las Vegas, Paris, Shanghai and Khartoum. Adapted material must carry the same licence. |

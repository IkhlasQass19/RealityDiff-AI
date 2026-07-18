# Image sources

* `china.jpg` is “IMG_2143” by Daniel Büchele (danielbuechele). [Original photograph](https://www.flickr.com/photos/danielbuechele/6061409035/) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
* `flower.jpg` is “A flower” by Vultilion, as credited by the original Flickr record. The scikit-learn distribution notice also names danielbuechele and links to vultilion. Both identifiers are retained in the original distribution notice beside this file. [Original photograph](https://www.flickr.com/photos/vultilion/6056698931/) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
* Both JPEGs are the exact sample files distributed with scikit-learn 1.8.0. The benchmark resizes and crops them, uses grayscale copies for marker composites, and applies geometric and photometric transformations. [Dataset description](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_sample_images.html).
* The metal calibration surface and all overlays are rendered procedurally in `evaluation/dataset.py`. The photo credits apply to all exported derivatives of the photographs.

## COCO val2017 photographs and instance annotations

| COCO image ID | Photograph and credited author | License |
| --- | --- | --- |
| 15272 | [Sakura and Traffic Light](https://www.flickr.com/photos/yoshikazut/8584364941/) by Yoshikazu TAKADA | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| 15746 | [Robot Fire Hydrant](https://www.flickr.com/photos/7577384@N04/3517907686/) by piddix | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |

The JPEGs are the photographers’ 640-pixel Flickr copies at the URLs identified in COCO val2017 metadata. Each image has license ID 4 in that release and the expected original dimensions. The six records for these images, categories and instance masks were extracted from COCO `instances_val2017.json` (see `coco/instances.json`). COCO Consortium annotations are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Engine inputs include exposure adjustments, viewpoint warps, and controlled object edits using those masks. These are constructed pairs of single photographs. [COCO dataset terms](https://cocodataset.org/dataset/termsofuse.htm).

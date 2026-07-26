import numpy as np

from evaluation import coco, dataset
from evaluation.metrics import associate, event_score, grounding, iou


def test_one_to_one_threshold_and_joint_event_localization():
    assert associate([1,2],[1],lambda a,b:1.) in ({0:0},{1:0})
    assert associate([1],[1],lambda a,b:.49)=={}
    change = {"kind":"relocated","label":"circle","before_box":[1,2,3,4],"after_box":[11,12,13,14]}
    assert event_score(change,change)==1
    assert event_score(change,dict(change,kind="added"))==0
    assert event_score(change,dict(change,after_box=[0,0,1,1]))==0
    assert iou([0,0,8,8],[0,0,4,8])==.5


def test_generated_truth_matches_edit_order_and_geometry():
    case = dataset.make_case("panel","mixed")
    assert {e["kind"] for e in case.events}=={"relocated","removed","added"}
    duplicate = dataset.make_case("panel","mixed")
    assert np.array_equal(case.after,duplicate.after)
    c = dataset.make_case("panel","relocated")
    a,b = [np.asarray(c.reference_mask(o,"after"))>0 for o in c.after_objects[:2]]
    assert not (a & b).any()
    view = dataset.make_case("temple","viewpoint")
    marker = view.after_objects[0]
    assert view.events==[]
    assert not np.array_equal(view.native_mask(marker,"after"),np.asarray(marker.mask())>0)


def test_coco_pairs_reference_independent_annotations():
    cases = list(coco.cases())
    assert len(cases)==8
    for c in cases:
        assert c.before.size==c.after.size
        if c.scenario in {"added","removed"}:
            assert len(c.events)==1
            assert c.events[0]["kind"]==c.scenario
        else:
            assert c.events==[]
            assert c.native_mask(c.after_objects[0],"after").shape==np.array(c.after).shape[:2]


def test_citation_requires_existing_record_matching_label_and_kind():
    changes = [{"id":"C01","kind":"added","label":"circle"}]
    assert grounding("The circle was added [C01].",changes,{"C01"})["supported"]==1
    for sentence in ("The circle was removed [C01].","The square was added [C01].","A circle was added [X]."):
        assert grounding(sentence,changes,{"C01"})["supported"]==0
    assert grounding("The circle was added [C01].",changes,set())["visually_correct"]==0

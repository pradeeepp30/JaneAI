import numpy as np
from research.phase5d2.registration import validate
from research.phase5d2.study import select


def test_sparse_correspondence_rejected():
    a=np.zeros((320,320,3),np.uint8)
    p=np.array([[2,2],[20,20]])
    assert validate(a,a,p,p)["status"]=="rejected"


def test_semantic_geometry_without_texture_rejected():
    a=np.zeros((320,320,3),np.uint8)
    p=np.array([(x,y) for x in range(30,300,60) for y in range(30,300,60)])
    assert validate(a,a,p,p)["status"]=="rejected"


def test_blank_selection_abstains():
    assert select(np.zeros((256,256,3),np.uint8)) is None

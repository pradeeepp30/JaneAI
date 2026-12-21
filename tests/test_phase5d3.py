import numpy as np
from research.phase5d3.align import error_px
from research.phase5d3.fusion import features


def test_native_transfer_units():
    identity=np.array([[1.,0.,0.],[0.,1.,0.]])
    displaced=identity.copy();displaced[:,2]=[3,4]
    assert error_px(identity,identity,(256,256))==0
    assert error_px(displaced,identity,(256,256))==5


def test_inverse_transform():
    forward=np.array([[1.2,0,8.],[0,.9,-4.]])
    inverse=np.linalg.inv(np.vstack([forward,[0,0,1]]))
    assert error_px(inverse,forward,(300,200))<1e-10


def test_format_ablation():
    assert features(.2,.3,1,False)==[.2,.3,1]
    assert features(.2,.3,0,True)==[.2,.3,0,0,0]

"""Small, serializable binary calibration and selective decision primitives."""
import hashlib
import json
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta
from sklearn.isotonic import IsotonicRegression


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def finite(values):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite vector")
    return x


def fit(scores, labels, method, semantics):
    x,y=finite(scores),finite(labels)
    if x.shape!=y.shape or set(y)!={0,1} or len(x)<4 or np.ptp(x)==0:
        raise ValueError("Fit requires both labels, paired observations and variable evidence")
    if semantics not in {"bounded_score","forecast","logit"}:
        raise ValueError("Unknown score semantics")
    if semantics!="logit" and (x.min()<0 or x.max()>1):
        raise ValueError("Invalid bounded input")
    if method=="temperature" and semantics!="logit":
        raise ValueError("Temperature requires a measured class-logit difference")
    if method=="identity" and semantics!="forecast":
        raise ValueError("Identity requires forecast semantics")
    if method=="beta" and semantics=="logit":
        raise ValueError("Beta requires bounded scores")
    spec=dict(method=method,semantics=semantics,range=[float(x.min()),float(x.max())])
    if method=="identity":
        return spec
    if method=="isotonic":
        iso=IsotonicRegression(out_of_bounds="clip").fit(x,y)
        return dict(spec,x=iso.X_thresholds_.tolist(),p=iso.y_thresholds_.tolist())
    if method=="temperature":
        X=x[:,None]
        initial=[1.]
        bounds=[(.01,100.)]
    elif method in {"platt","beta"}:
        clipped=np.clip(x,1e-8,1-1e-8)
        X=np.column_stack([x,np.ones(len(x))]) if method=="platt" else np.column_stack([np.log(clipped),-np.log1p(-clipped),np.ones(len(x))])
        initial=[1.]*(X.shape[1]-1)+[0.]
        bounds=[(0,100.)]*(X.shape[1]-1)+[(None,None)]
    else:
        raise ValueError("Unknown method")
    def objective(w):
        z=X@w
        penalty=np.zeros_like(w) if method=="temperature" else np.r_[.01*w[:-1],0.]
        return float(np.mean(np.logaddexp(0,z)-y*z)+.5*w@penalty), X.T@(expit(z)-y)/len(x)+penalty
    result=minimize(objective,initial,jac=True,bounds=bounds,method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return dict(spec,w=result.x.tolist())


def predict(spec,scores):
    x=finite(scores)
    if spec["semantics"]!="logit" and (x.min()<0 or x.max()>1):
        raise ValueError("Bounded score outside [0,1]")
    m=spec["method"]
    if m=="identity":
        return x
    if m=="isotonic":
        return np.interp(x,spec["x"],spec["p"])
    w=spec["w"]
    if m=="temperature":
        return expit(w[0]*x)
    if m=="platt":
        return expit(w[0]*x+w[1])
    if m!="beta":
        raise ValueError("Unknown method")
    x=np.clip(x,1e-8,1-1e-8)
    return expit(w[0]*np.log(x)-w[1]*np.log1p(-x)+w[2])


def upper_bound(errors,n,alpha=.05):
    if not 0<=errors<=n or n<1 or not 0<alpha<1:
        raise ValueError("Invalid binomial endpoint")
    return 1. if errors==n else float(beta.ppf(1-alpha,errors+1,n-errors))


def conformal_q(family_errors,alpha=.1):
    s=np.sort(finite(family_errors))
    if not 0<alpha<1 or min(s)<0 or max(s)>1:
        raise ValueError("Invalid conformal inputs")
    k=math.ceil((len(s)+1)*(1-alpha))
    return 1. if k>len(s) else float(s[k-1])


def decision(p,low,high):
    if not 0<=low<=high<=1 or not np.isfinite(p) or not 0<=p<=1:
        raise ValueError("Invalid decision inputs")
    return "positive" if p>high else "negative" if p<low else "abstain"


def apply_profile(profile,context,score,*,actual_format=None,expected_id=None,arm=None):
    body={k:v for k,v in profile.items() if k!="id"}
    if digest(body)!=profile.get("id"):
        raise ValueError("Profile integrity mismatch")
    stale=expected_id is not None and expected_id!=profile["id"]
    unsupported=actual_format not in profile["context"]["formats"]
    outside=arm not in {"500_jpeg","500_png","1024_png","1024_jpeg"} or (arm and arm.split("_")[-1].upper()!=actual_format)
    if stale or outside or unsupported or context!=profile["context"] or score is None or not np.isfinite(score):
        return dict(status="ineligible",forecast=None,decision="abstain")
    p=float(predict(profile["fit"],[score])[0])
    return dict(status="exploratory",forecast=p,decision=decision(p,*profile["cutoffs"]))


def disjoint(partitions):
    seen=set()
    for groups in partitions:
        groups=set(groups)
        if not groups or None in groups or "" in groups or seen & groups:
            raise ValueError("Missing or overlapping family")
        seen.update(groups)


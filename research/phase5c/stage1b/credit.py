"""Resolve public item attribution using the photo ID encoded in the short link."""
import re
from urllib.parse import urlencode

from requests import HTTPError
from .acquire import BASE,OUT,fetch,read,save,sha


def short_id(number):
    alphabet="123456789abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ"
    result=""
    while number:
        number,remainder=divmod(number,58)
        result=alphabet[remainder]+result
    return result


def main():
    items=[(r["source_id"],r["photo"]["flickr_url"]) for r in read(OUT/"traditional.json")+read(OUT/"modern.json")]
    items += [(135561,"123820091"),(173008,"1157171906")]
    rows=[]
    for source,url in items:
        photo=url if url.isdigit() else re.search(r"/(\d+)_",url)[1]
        link="https://flic.kr/p/"+short_id(int(photo))
        endpoint="https://www.flickr.com/services/oembed/?"+urlencode(dict(url=link,format="json"))
        row=dict(coco_id=source,photo_id=photo,photo_link=link,endpoint=endpoint)
        try:
            p=fetch("expansion/credits/"+photo+".json",endpoint,32768)
            doc=read(p)
            if not doc.get("author_name") or not doc.get("author_url") or photo+"_" not in doc.get("url",""):
                raise ValueError("incomplete or mismatched publisher attribution")
            row.update(credit=doc["author_name"],author_url=doc["author_url"],title=doc.get("title"),response_sha256=sha(p))
        except HTTPError as exc:
            if exc.response.status_code!=404:raise
            row.update(credit=None,http_status=404)
        rows.append(row)
    save(OUT/"credits.json",rows)


if __name__=="__main__":main()

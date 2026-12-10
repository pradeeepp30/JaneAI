"""Normalize bounded metadata declarations and describe inconsistencies without scoring."""
from datetime import datetime, timedelta, timezone
import re


def timestamp(value):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not re.match(r"^\d{4}[-:]?\d{2}[-:]?\d{2}", value):
        return None
    if re.match(r"^\d{4}:\d\d:\d\d",value):
        value = value[:10].replace(":","-") + value[10:]
    try:
        return datetime.fromisoformat(value.replace("Z","+00:00"))
    except ValueError:
        return None


def analyze_metadata(properties):
    exif, iptc, xmp = (properties.get(k,{}) for k in ("exif","iptc","xmp"))
    observations, dates = [], []
    def note(id_, source, value, expected, description, priority="review"):
        observations.append({"id":id_, "source":source, "observed":value, "expected":expected,
                             "priority":priority, "description":description, "explanation":description,
                             "verification":"unverified_metadata",
                             "limitations":"Exports, metadata edits and incomplete camera records can produce this finding."})
    for kind, source, field, mapping in (
            ("capture","EXIF","captured_at",exif), ("creation","EXIF","digitized_at",exif),
            ("modification","EXIF","modified_at",exif), ("creation","XMP","CreateDate",xmp),
            ("modification","XMP","ModifyDate",xmp), ("creation","IPTC","created_date",iptc)):
        value=mapping.get(field)
        if not value:
            continue
        declaration=value
        if source == "EXIF":
            offset=exif.get({"capture":"capture_offset","creation":"digitized_offset",
                             "modification":"modified_offset"}[kind],"")
            if re.fullmatch(r"[+-]\d{2}:\d{2}",offset):
                declaration+=offset
        if source=="IPTC" and iptc.get("created_time"):
            declaration+="T"+iptc["created_time"]
        parsed=timestamp(declaration)
        dates.append({"kind":kind,"source":source,"field":field,"declared":declaration,
                      "timestamp":parsed.isoformat() if parsed else None})
        if not parsed:
            note("invalid_timestamp",source,declaration,"Recognizable calendar date","The declared timestamp could not be parsed.")
    for source in ("EXIF","XMP"):
        creation=next((timestamp(d["timestamp"]) for d in dates if d["source"]==source and d["kind"] in {"creation","capture"}),None)
        modified=next((timestamp(d["timestamp"]) for d in dates if d["source"]==source and d["kind"]=="modification"),None)
        if creation and modified and bool(creation.tzinfo)==bool(modified.tzinfo) and modified<creation:
            note("reversed_timestamps",source,modified.isoformat(),"Modification at or after creation","The declared modification predates creation.")
    creations=[d for d in dates if d["kind"]=="creation" and d["timestamp"]]
    comparable=[timestamp(d["timestamp"]).astimezone(timezone.utc) for d in creations if timestamp(d["timestamp"]).tzinfo]
    if len(comparable)>1 and max(comparable)-min(comparable)>timedelta(days=1):
        note("creation_time_conflict","EXIF/IPTC/XMP",[d["declared"] for d in creations],"Comparable creation dates within one day","Metadata namespaces describe different creation dates.")
    for key, actual in (("pixel_width",properties["width"]),("pixel_height",properties["height"])):
        value=exif.get(key)
        if value and value!=str(actual):
            note("dimension_mismatch","EXIF",{key:value},"Stored dimension "+str(actual),"Declared and decoded dimensions differ.")
    if exif.get("orientation") and xmp.get("Orientation") and exif["orientation"]!=xmp["Orientation"]:
        note("orientation_conflict","EXIF/XMP",[exif["orientation"],xmp["Orientation"]],"Matching orientation","Orientation declarations disagree.")
    if bool(exif.get("camera_make")) != bool(exif.get("camera_model")):
        note("incomplete_camera","EXIF","Only one camera field present","Make and model together","Camera identification is incomplete.","informational")
    if properties.get("declared_software"):
        note("software_declared","EXIF/XMP",properties["declared_software"],"Author-declared software",
             "The file declares software associated with its creation or processing.","informational")
    if any(f["kind"]=="ai_source_claim" for f in properties["findings"]):
        note("ai_source_declaration","XMP/embedded text","AI source term","Independent source verification",
             "An editable field declares an AI media source.")
    status = ("Review recommended" if any(o["priority"]=="review" for o in observations) else
              "No observed inconsistencies" if exif or iptc or xmp else "Insufficient information")
    return {"status":status,"timestamps":dates,"indicators":observations}

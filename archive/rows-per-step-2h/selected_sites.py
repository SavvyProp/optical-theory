"""Reproduce the occupied-site ledgers of the cases identified in selection.json."""
import json
from area import HERE, occupied


def main():
    choices=json.loads((HERE/"selection.json").read_text())
    output={}
    for label,records in choices["circuits"].items():
        same=[]
        for path in records:
            data=json.loads((HERE/path).read_text())
            same.append(dict(result=path,mean_fj=data["mean_total_fj"],
                             field_rms=[data["one_stage_rms"],data["two_stage_rms"]],
                             logical_rms=data["logical_rms"], weakest_local_gain_db=data["worst_local_gain_db"],
                             low=occupied(data,"low"),component=occupied(data,"component")))
        output[label]=same
    (HERE/"selected-sites.json").write_text(json.dumps(output,indent=1)+"\n")


if __name__=="__main__":
    main()

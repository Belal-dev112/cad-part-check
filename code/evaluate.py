"""Compare reports with labels assigned by eye (not official ground truth). Usage: python evaluate.py output"""
import json
import sys

ABSENT = {"tc1_Real": [], "tc1_Test1": ["washer (top_right)", "bolt_head (top_right)"], "tc1_Test2": [],
          "tc1_Test3": ["bolt_head (top_left)"], "tc2_Real": ["bolt (top_left)", "bolt (top_right)"]}
def main():
    total = good = 0
    for case, absent in ABSENT.items():
        for p in json.load(open(f"{sys.argv[1]}/{case}/report.json"))["parts"]:
            if p["status"] == "NOT_VISIBLE":
                continue
            want = "ABSENT" if p["name"] in absent else "PRESENT"
            total += 1
            good += p["status"] == want
            if p["status"] != want:
                print(f"{case}: {p['name']} expected {want}, got {p['status']}")
    print(f"{good}/{total} visible-part decisions match the visual labels")


if __name__ == "__main__":
    main()

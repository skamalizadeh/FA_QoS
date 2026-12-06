"""Builds functional groups of QWS services from service names (keyword rules + explicit exclusions).
Writes results/functional_groups.csv (group, qws_row_index; row index = 0-based position in QWS2.txt data rows)
and prints the service names of every group for manual verification:  python functional_groups.py"""
import csv, re, sys
from collections import OrderedDict

RULES = OrderedDict([  # group: (include regex on lower-cased name, exclude regex)
    ("email-validation", (r"e-?mail", r"timedateemail|sendemail")),
    ("sms",              (r"sms|textmessag", r"bushism|ismsservice")),
    ("currency",         (r"currenc|exchangerate", r"cooccurrence")),
    ("stock-quote",      (r"stock|quotes?$|quotes|xignitequotes", r"random quote|quoteoftheday|quotemachine|stockhistory")),
    ("geocoding",        (r"geocod|geocoder|geoip|geocode", r"")),
    ("address-zip",      (r"zip|address", r"emailaddress|addressbook|addressmanager|geoaddress|zip2geo|locationbyzip")),
    ("holiday",          (r"holiday", r"")),
    ("news",             (r"news", r"nra_|newseq|searchengine|newsreaderservice")),
    ("phone",            (r"phone", r"fax|geophone")),
    ("flight-airport",   (r"flight|airport|airline", r"")),
])

def load_names(path="data/qws2.txt"):
    rows = [l.rstrip("\n").split(",") for l in open(path, encoding="latin-1") if l.strip() and not l.startswith("#")]
    return [r[9] for r in rows]

def build(names=None):
    names = names or load_names(); groups = OrderedDict()
    for g, (inc, exc) in RULES.items():
        groups[g] = [i for i, n in enumerate(names)
                     if re.search(inc, n.lower()) and not (exc and re.search(exc, n.lower()))]
    return groups

def assign_unique(groups):
    """A service belongs to the first group that claims it."""
    seen, out = set(), OrderedDict()
    for g, idx in groups.items():
        out[g] = [i for i in idx if i not in seen]; seen.update(out[g])
    return out

if __name__ == "__main__":
    names = load_names(); G = assign_unique(build(names))
    with open("results/functional_groups.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["group", "qws_row_index"])
        for g, idx in G.items():
            for i in idx: w.writerow([g, i])
    print("total services:", sum(len(v) for v in G.values()))
    for g, idx in G.items():
        print(f"\n## {g} ({len(idx)})"); print("; ".join(names[i] for i in idx))

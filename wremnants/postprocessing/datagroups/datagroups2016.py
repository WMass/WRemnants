"""
Define the datagroups objects with individual datagroup objects and it's members.
This one is for the single muon and dimuon analysis at high PU used for 2016 postVFP analysis but it may be used also for other, similar analyses.
"""

from wums import logging

logger = logging.child_logger(__name__)

# Groups of several processes, by the prefixes of their member names. They pool the
# MC statistics of their components into one template per bin; each systematic keeps
# acting on the components it is defined for (Datagroups.resolveProcesses). A member
# whose name matches the prefixes of several components goes to the one with the
# longest matching prefix.
merged_groups = {
    "Z": {
        "Zmumu": ["Zmumu"],
        "Ztautau": ["Ztautau"],
        # 2 m_mu < m < 10 GeV, no QCD theory corrections, its own MiNNLO scale uncertainties
        "ZmumuLowMass": ["Zmumu2to10", "Zmumu0p2to2"],
    },
    "W": {
        "Wmunu": ["Wplusmunu", "Wminusmunu", "Wmunu"],
        "Wtaunu": ["Wplustaunu", "Wminustaunu", "Wtaunu"],
    },
    "TopVV": {
        "Top": ["Top", "SingleT", "TT"],
        "NonpromptTop": ["NonpromptTop"],
        "Diboson": ["Diboson", "WW", "WZ", "ZZ"],
    },
    # gamma q -> V q' and gamma gamma -> l l, with separate normalization uncertainties
    "PhotonInduced": {"PhotonInducedQG": ["QG"], "PhotonInducedGG": ["GG"]},
    # prompt onia -> mu mu, part of what the fakes absorb otherwise: one component per
    # resonance, each with its own normalization uncertainty
    "Quarkonia": {
        "Upsilon1S": ["Upsilon1S"],
        "Upsilon2S": ["Upsilon2S"],
        "Upsilon3S": ["Upsilon3S"],
        "JPsi": ["JPsi"],
        "Psi2S": ["Psi2S"],
    },
}


def add_merged_group(dg, name, split=False):
    """The group `name` of merged_groups, or with `split` its components as groups"""
    components = {
        c: dg.get_members_from_results(startswith=prefixes)
        for c, prefixes in merged_groups[name].items()
    }

    def longest_prefix(c, member):
        return max(
            (len(x) for x in merged_groups[name][c] if member.startswith(x)), default=-1
        )

    # each member only in the component with its longest matching prefix
    for c, members in components.items():
        for m in list(members):
            if any(
                longest_prefix(o, m) > longest_prefix(c, m)
                for o in components
                if o != c and m in components[o]
            ):
                del members[m]
    components = {c: members for c, members in components.items() if members}
    if not components:
        # e.g. auxiliary samples that were not loaded: an empty group has no
        # histograms and would break the fit setup
        logger.debug(f"No members for the merged group {name}, it is not added")
        return
    if split:
        for c, members in components.items():
            dg.addGroup(c, members=members)
        return
    dg.addGroup(
        name,
        members={k: v for members in components.values() for k, v in members.items()},
        components={c: list(members) for c, members in components.items()},
    )


def make_datagroups_2016(
    dg,
    pseudodata_pdfset=None,
    excludeGroups=None,
    filterGroups=None,
):
    # reset datagroups
    dg.groups = {}

    # merged groups whose components are groups of their own: Datagroups splitGroups
    # (True for all), e.g. in the fits where the muon channel is the signal and the tau
    # one a background, and W and Z for the gen-level fits
    to_split = dg.splitGroups if not isinstance(dg.splitGroups, bool) else []
    split = lambda name: (
        dg.splitGroups is True
        or name in to_split
        or (dg.mode == "vgen" and name in ["W", "Z"])
    )

    dg.addGroup(
        "Data",
        members=dg.get_members_from_results(is_data=True),
    )
    add_merged_group(dg, "Z", split=split("Z"))
    add_merged_group(dg, "PhotonInduced", split=split("PhotonInduced"))
    add_merged_group(dg, "Quarkonia", split=split("Quarkonia"))

    if pseudodata_pdfset:
        dg.addGroup(
            f"pdf{pseudodata_pdfset.upper()}_sum",
            label=f"pdf{pseudodata_pdfset.upper()}",
            color="dimgray",
        )
    add_merged_group(dg, "W", split=split("W"))
    add_merged_group(dg, "TopVV", split=split("TopVV"))
    if dg.mode in ["vgen", "w_mass"]:
        dg.addGroup(
            "QCD",
            members=dg.get_members_from_results(startswith=["QCD"]),
        )
    else:
        other_members = dg.get_members_from_results(
            not_startswith=[
                "Zmumu",
                "Ztautau",
                "QCD",
                "GG",
                "QG",
                "Upsilon",
                "JPsi",
                "Psi2S",
                "Wplusmunu",
                "Wminusmunu",
                "Wmunu",
                "Wplustaunu",
                "Wminustaunu",
                "Wtaunu",
                "Top",
                "NonpromptTop",
                "SingleT",
                "TT",
                "Diboson",
                "WW",
                "WZ",
                "ZZ",
            ]
        )
        if len(other_members):
            dg.addGroup("Other", members=other_members)

    dg.filterGroups(filterGroups)
    dg.excludeGroups(excludeGroups)

    if dg.mode == "w_mass":
        # add all processes to the fake contributions after filtered and excluded groups
        dg.addGroup(
            "Fake",
            members=[
                member
                for sublist in [v.members for k, v in dg.groups.items() if k != "QCD"]
                for member in sublist
            ],
            scale=lambda x: 1.0 if x.is_data else -1,
        )
        dg.filterGroups(filterGroups)
        dg.excludeGroups(excludeGroups)

    return dg

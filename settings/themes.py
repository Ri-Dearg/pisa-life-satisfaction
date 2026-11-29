"""Thematic groups for the derived variables and question stems, from their labels in the PISA 2025 file."""
from __future__ import annotations

DERIVED_THEME = {
    # Background and socio-economic status
    **{v: "Background and SES" for v in ["MALE", "AGE", "GRADE", "ISCEDP", "ESCS", "HOMEPOS", "HISEI", "HISCED",
                                         "PAREDINT", "BP1MJ", "BP2MJ", "P1ISCED", "P2ISCED", "IMMIG", "LANGN",
                                         "BICT_P1", "BICT_P2", "BICT_S", "REPEAT"]},
    **{v: "Aspirations" for v in ["BSMJ", "EXPECEDU", "SISCO"]},
    **{v: "School climate and relationships" for v in ["BELONG", "BULLIED", "FEELSAFE", "TEACHSUP", "DISCLISCI",
                                                       "SKIPPING", "TARDYSD"]},
    **{v: "Science learning" for v in ["COGACSC", "SCIECOLLR", "JOYSCIE", "EFFSCIE", "STBELSCIE", "ENGSCIPR", "OPENVLRN"]},
    **{v: "Environment" for v in ["ENVAPART", "COLLENEFF", "ENVCAPCH", "ENVAWARE"]},
    **{v: "Social-emotional and learning skills" for v in ["PERSEV", "CURIO", "ENPROBS", "COGABIL", "GOALSET", "SELFREG"]},
    "FAMSUP": "Family",
    **{v: "Life outside school" for v in ["EXERPRAC", "WORKPAY"]},
    **{v: "Digital" for v in ["ICTSCH", "ICTHOME", "ICTQUAL", "ICTFEED", "ICTOUT", "ICTWKDY", "ICTWKEND", "ICTREG",
                              "ICTINFO", "DIGINTLRN", "INTICT", "SOIAICT", "ICTAVHOME", "ICTAVSCH", "ICTDISTR",
                              "AIUSESCH", "ICTRES"]},
    **{v: "Parent questionnaire" for v in ["PRESUPP", "FSCISUP", "FGENSUP", "PQSCAR", "PQGENSCI", "PQENPERC", "PQENVOPT",
                                           "PARINVOL", "PQSCHOOL", "PQFEED", "PVDRSCUSE", "PQSELFREG", "PQDIGEFF", "PAREXPT"]},
    **{v: "ID-like (not a feature)" for v in ["OCOP1", "OCOP2", "COBN_P1", "COBN_P2"]},
}

STEM_THEME = {
    **{s: "Background and SES" for s in ["ST001", "ST003", "ST004", "ST250", "ST251", "ST254", "ST255", "ST488", "ST401",
                                         "ST403", "ST405", "ST410", "ST413", "ST414", "ST021", "ST022", "ST333", "ST253"]},
    **{s: "Schooling history" for s in ["ST125", "ST127", "ST226"]},
    **{s: "School climate and relationships" for s in ["ST034", "ST038", "ST265", "ST062"]},
    **{s: "Science learning" for s in ["ST097", "ST100", "ST104", "ST469", "ST468", "ST531", "ST094", "ST129", "ST131",
                                       "ST515", "ST502"]},
    **{s: "Environment" for s in ["ST501", "ST495", "ST496", "ST499", "ST500", "ST498", "ST092", "ST533"]},
    **{s: "Study time" for s in ["ST071", "ST296"]},
    **{s: "Life outside school" for s in ["ST294", "ST295"]},
    **{s: "Digital" for s in ["ST326", "IC173", "ST436", "ST437", "ST438", "ST322", "IC170", "IC171", "IC172", "IC175",
                              "IC176", "IC177", "IC178", "IC179", "IC180", "IC181", "IC182", "IC400", "IC401"]},
    "ST300": "Family",
    **{s: "Aspirations" for s in ["ST327", "ST516", "ST324", "ST527", "ST528"]},
    **{s: "Beliefs" for s in ["ST493", "ST420"]},
    **{s: "Social-emotional and learning skills" for s in ["ST307", "ST301", "ST435", "ST216", "ST432", "ST433", "ST434"]},
    "ST016": "Target (life satisfaction)",
    "ST331": "Test effort (not a feature)",
}


def theme_of(var: str, stem: str | None) -> str:
    if var in DERIVED_THEME:
        return DERIVED_THEME[var]
    if stem and stem.startswith("PA"):
        return "Parent questionnaire"
    return STEM_THEME.get(stem or "", "Unassigned")

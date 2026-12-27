def answer(data):
    text = data.get("text")
    if not isinstance(text, str):
        return None
    months = ["january", "february", "march", "april", "may", "june", "july",
              "august", "september", "october", "november", "december"]
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    s = text.replace(",", " ").replace(".", " ")
    parts = s.split()
    parts = [p for p in parts if p.lower() not in days and p.lower() not in [d[:3] for d in days] or p.lower() in months]
    month = None
    day = None
    year = None
    for p in parts:
        pl = p.lower()
        if pl in months:
            m = months.index(pl) + 1
        elif len(pl) == 3 and pl in [x[:3] for x in months]:
            m = [x[:3] for x in months].index(pl) + 1
        elif pl == "sept":
            m = 9
        else:
            m = None
        if m is not None:
            if month is not None:
                return None
            month = m
            continue
        q = pl
        for suf in ["st", "nd", "rd", "th"]:
            if q.endswith(suf) and q[:-2].isdigit():
                q = q[:-2]
                break
        if not q.isdigit():
            return None
        if len(q) == 4:
            if year is not None:
                return None
            year = int(q)
        elif len(q) <= 2:
            if day is not None:
                return None
            day = int(q)
        else:
            return None
    if month is None or day is None or year is None:
        return None
    leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
    mdays = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    if day < 1 or day > mdays[month - 1]:
        return None
    return {"iso_date": str(year).zfill(4) + "-" + str(month).zfill(2) + "-" + str(day).zfill(2)}

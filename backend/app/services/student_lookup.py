"""Student verification layer.

V1: in-memory synthetic roster (mentor dataset students), so matching works
offline. V2: implement SheetsStudentLookup below using the Google Sheets API —
read the roster from a spreadsheet with the same columns and keep this exact
match() signature: registration_number, name, email in; StudentRecord or None out.
"""

from app.schemas import StudentRecord

ROSTER: list[StudentRecord] = [
    StudentRecord(registration_number="REG2021001", name="Aarav Sharma", email="aarav.sharma@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021007", name="Diya Patel", email="diya.patel@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021009", name="Anjali Verma", email="anjali.verma@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021012", name="Dev Malhotra", email="dev.malhotra@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021015", name="Ishita Rao", email="ishita.rao@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021017", name="Nikhil Singh", email="nikhil.singh@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021018", name="Ryan Dsouza", email="ryan.dsouza@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021022", name="Kabir Nair", email="kabir.nair@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021026", name="Vivaan Gupta", email="vivaan.gupta@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021028", name="Rahul Krishnan", email="rahul.krishnan@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021031", name="Nisha Iyer", email="nisha.iyer@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021033", name="Meher Kapoor", email="meher.kapoor@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021034", name="Arjun Malhotra", email="arjun.malhotra@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021038", name="Kunal Joshi", email="kunal.joshi@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021042", name="Sara Menon", email="sara.menon@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021044", name="Aisha Khan", email="aisha.khan@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021045", name="Priya Desai", email="priya.desai@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021046", name="Tara Bose", email="tara.bose@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021058", name="Farah Sheikh", email="farah.sheikh@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2021063", name="Omkar Deshpande", email="omkar.deshpande@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2022002", name="Sneha Pillai", email="sneha.pillai@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2022004", name="Aditya Kulkarni", email="aditya.kulkarni@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2022009", name="Riya Sethi", email="riya.sethi@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2022051", name="Arjun Mehta", email="arjun.mehta@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2022071", name="Zoya Ahmed", email="zoya.ahmed@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2022077", name="Priyanka Nair", email="priyanka.nair@student.moderncampus.edu"),
    StudentRecord(registration_number="REG2024067", name="Neha Singh", email="neha.singh@student.moderncampus.edu"),
]

_BY_REG = {s.registration_number: s for s in ROSTER}
_BY_EMAIL = {s.email.lower(): s for s in ROSTER}


class RosterLookup:
    def match(
        self,
        registration_number: str | None,
        name: str | None,
        email: str | None,
    ) -> tuple[StudentRecord | None, list[str]]:
        """Return (record, problems). A match requires the registration number
        (or the institutional sender address) to resolve. A reg number that
        resolves to a DIFFERENT student is a hard escalation signal."""
        problems: list[str] = []
        reg = registration_number.strip().upper() if registration_number and registration_number.strip() else None
        mail = email.strip().lower() if email and email.strip() else None
        claimed_name = " ".join(name.split()).lower() if name and name.strip() else None

        record = None
        if reg:
            record = _BY_REG.get(reg)
            if record is None:
                # Do not silently fall back to sender email when an explicit
                # registration number fails to match the roster.
                problems.append("Registration number not found in roster")
        elif mail:
            record = _BY_EMAIL.get(mail)
            if record is None:
                problems.append("Sender email not recognised as a student address")

        if record and mail and record.email.lower() != mail:
            problems.append("Sender does not match registration number")
            record = None

        if record and claimed_name:
            roster_name = " ".join(record.name.split()).lower()
            if claimed_name != roster_name:
                problems.append("Claimed name does not match roster record")
                record = None

        if record is None and not reg and not mail:
            problems.append("No identity information available")
        return record, problems


class SheetsStudentLookup(RosterLookup):
    """TODO (V2): load ROSTER from the Google Sheets student roster via the
    Sheets API (service account + read-only scope) at startup or per request,
    then reuse the inherited match() logic unchanged."""

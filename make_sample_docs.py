"""Generates docs/sample_employee_handbook.pdf (fictional Acme Corp handbook, 1 topic per page)
and docs/mit_license.pdf (the public MIT licence text)."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, PageBreak, Spacer

ss = getSampleStyleSheet()

HANDBOOK = [
 ("1. Welcome to Acme Corp", [
  ("1.1 About this handbook", "This handbook describes how Acme Corp works and what you can expect from us. It applies to all employees. The handbook is updated every January by the People team."),
  ("1.2 Working hours", "Standard working hours are 9:30 to 18:00, Monday to Friday, with a one hour lunch break. Core collaboration hours are 11:00 to 16:00, when employees are expected to be available for meetings."),
  ("1.3 Probation", "All new employees serve a probation period of 90 days. Performance is reviewed at day 45 and day 90.")]),
 ("2. Leave Policy", [
  ("2.1 Paid annual leave", "New hires receive 18 days of paid annual leave per year. Leave accrues from the first day of employment and is prorated monthly. Employees request leave through the HR portal at least 5 working days in advance."),
  ("2.2 Sick leave", "Employees receive 10 days of paid sick leave per year. A medical certificate is required when sick leave exceeds 3 consecutive days."),
  ("2.3 Parental leave", "Primary caregivers receive 26 weeks of paid parental leave. Secondary caregivers receive 4 weeks of paid parental leave. Leave must be taken within 12 months of the birth or adoption."),
  ("2.4 Carryover", "Up to 5 unused annual leave days may be carried over into the next year. Carried over days expire on March 31.")]),
 ("3. Remote and Hybrid Work", [
  ("3.1 Remote work eligibility", "After completing probation, employees may work remotely up to 3 days per week with manager approval. Fully remote arrangements need written approval from a department director."),
  ("3.2 Home office stipend", "Employees receive a one-time home office stipend of $400 to buy a desk, chair, or monitor. Acme also reimburses internet costs up to $30 per month for remote employees.")]),
 ("4. Expenses and Travel", [
  ("4.1 Submitting expenses", "Expense claims must be submitted within 30 days of the purchase date using the Finance portal, with receipts attached. Claims submitted later than 30 days will not be reimbursed."),
  ("4.2 Business travel", "Flights under 6 hours must be booked in economy class. The daily meal allowance during business travel is $50. Any single expense above $1,000 requires prior approval from a director."),
  ("4.3 Learning budget", "Each employee has a learning budget of $1,200 per year for courses, books, and conferences.")]),
 ("5. Information Security", [
  ("5.1 Passwords and access", "Passwords must be at least 14 characters long. Multi-factor authentication is mandatory for all company accounts."),
  ("5.2 Devices", "Company laptops must have full disk encryption enabled. Personal USB drives must not be connected to company devices."),
  ("5.3 Incident reporting", "Any suspected security incident, including lost devices and phishing emails that were clicked, must be reported to the security team within 24 hours at security@acme.example.")]),
 ("6. Performance and Exit", [
  ("6.1 Performance reviews", "Formal performance reviews take place twice a year, in June and December. Reviews are based on goals agreed with your manager."),
  ("6.2 Resignation", "Employees who resign must give 60 days written notice. Unused leave is paid out on the last working day."),
  ("6.3 Raising concerns", "Concerns about harassment or discrimination can be raised confidentially with HR at hr@acme.example. Acme does not tolerate retaliation against anyone who raises a concern in good faith.")]),
]

def handbook(path):
    doc = SimpleDocTemplate(path, pagesize=A4, title="Acme Corp Employee Handbook")
    out = [Paragraph("Acme Corp Employee Handbook (sample)", ss["Title"]), Spacer(1, 12)]
    for n, (title, secs) in enumerate(HANDBOOK):
        if n: out.append(PageBreak())
        out.append(Paragraph(title, ss["Heading1"]))
        for h, body in secs:
            out += [Paragraph(h, ss["Heading3"]), Paragraph(body, ss["BodyText"]), Spacer(1, 8)]
    doc.build(out)

MIT = """MIT License

Copyright (c) <year> <copyright holders>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""

def mit(path):
    doc = SimpleDocTemplate(path, pagesize=A4, title="MIT License")
    doc.build([Paragraph(p.replace("&", "&amp;"), ss["BodyText"]) if i else Paragraph(p, ss["Title"])
               for i, p in enumerate(MIT.split("\n\n"))])

if __name__ == "__main__":
    import os; os.makedirs("docs", exist_ok=True)
    handbook("docs/sample_employee_handbook.pdf"); mit("docs/mit_license.pdf")
    print("Created docs/sample_employee_handbook.pdf and docs/mit_license.pdf")

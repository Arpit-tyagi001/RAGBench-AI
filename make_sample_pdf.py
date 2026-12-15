import pymupdf

page1 = """Student Hostel Rules

Quiet hours are from 10 PM to 6 AM. Visitors are allowed only in the common room between 4 PM and 7 PM. Students must return to the hostel before 9 PM on weekdays."""

page2 = """Hostel Facilities

The mess serves breakfast from 7 AM to 9 AM, lunch from 12 PM to 2 PM and dinner from 7 PM to 9 PM. Laundry service is available on Tuesdays and Fridays. Complaints about maintenance should be filed using Form HST-310."""

doc = pymupdf.open()
for text in (page1, page2):
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 545, 400), text, fontsize=12)
doc.save("data/samples/hostel_rules.pdf")
print("saved data/samples/hostel_rules.pdf")
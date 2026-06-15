"""
Generates a sample source PDF for the RAG pipeline:
    eBook-How-to-Build-a-Career-in-AI.pdf

The text below is ORIGINAL filler content written to resemble general career
advice for working in AI. It exists only so the RAG pipeline has real document
text to chunk, embed, retrieve, and answer from. It is NOT the DeepLearning.AI
ebook. Replace this PDF with any document of your own whenever you like.
"""

from fpdf import FPDF

# Each tuple is (section heading, list of paragraphs).
SECTIONS = [
    (
        "Introduction: Building a Career in AI",
        [
            "A career in AI is built in three broad phases: learning the "
            "foundational skills, working on projects, and finding a job. These "
            "phases overlap and repeat. You keep learning while you build "
            "projects, and you keep building projects even after you are hired. "
            "Treating the journey as a loop rather than a straight line keeps "
            "your skills current as the field changes.",
            "The keys to a successful career in AI are consistent learning, a "
            "portfolio of concrete projects, a supportive community, and "
            "patience. Technical depth matters, but so do communication, "
            "teamwork, and the judgment to pick problems worth solving.",
        ],
    ),
    (
        "Learning Foundational Skills",
        [
            "Start with the core technical skills: programming in Python, the "
            "mathematics of machine learning such as linear algebra, probability "
            "and statistics, and the practical use of common libraries and "
            "tools. Depth in a few foundational areas is more valuable than a "
            "shallow familiarity with many trendy topics.",
            "Learning is most effective when it is steady. A small amount of "
            "focused study every day compounds far more than occasional bursts. "
            "Pair what you read with hands-on practice, because skills become "
            "real only when you apply them to actual problems.",
        ],
    ),
    (
        "Finding Projects to Build Your Experience",
        [
            "When finding projects to build your experience, take these steps. "
            "First, start small and pick a project you can finish in a short "
            "time, so you build the habit of completing work. Second, choose a "
            "problem you genuinely care about, because motivation carries you "
            "through the hard parts. Third, make sure the project uses a skill "
            "you want to grow, so the effort doubles as deliberate practice.",
            "Fourth, scope the project so the data and tools are actually "
            "available to you. Fifth, write down what you learned when you "
            "finish, and share it publicly. Each completed project makes the "
            "next one easier and gives you something concrete to show.",
            "Good project ideas often come from your own daily life, from open "
            "datasets, from reproducing a paper or a tutorial and then extending "
            "it, or from a small need at your workplace or community.",
        ],
    ),
    (
        "Getting Started on a Personal Project in AI",
        [
            "To get started on a personal project in AI, define one clear "
            "question you want to answer and the smallest version of a result "
            "that would count as success. Resist the urge to build everything "
            "at once; a working tiny prototype beats an unfinished grand plan.",
            "Gather a small, clean dataset, build a simple baseline model, and "
            "only then add complexity. Measure your results against the "
            "baseline so you can tell whether each change actually helps. "
            "Document your steps as you go so the project is easy to explain "
            "later.",
        ],
    ),
    (
        "Building a Portfolio of AI Projects",
        [
            "To build a portfolio of AI projects, aim for a progression that "
            "shows growth. Begin with small, self-contained projects and move "
            "toward larger, more ambitious ones over time. A reviewer should be "
            "able to see that you took on increasing responsibility and "
            "complexity.",
            "For each project, present it clearly: state the problem, your "
            "approach, the result, and what you would do differently next time. "
            "Communicating the work well is as important as the work itself, "
            "because it shows you can make your reasoning understandable to "
            "others. Host the code openly and write a short, readable summary "
            "for each project.",
        ],
    ),
    (
        "Finding the Right AI Job for You",
        [
            "The right AI job depends on which part of the work energizes you. "
            "Some people love research and pushing the boundary of what is "
            "possible. Others prefer applied engineering, turning models into "
            "reliable products. Others focus on data, infrastructure, or the "
            "platforms that make AI systems run in production.",
            "To find the right role, reflect on the tasks you enjoyed most in "
            "your projects, talk to people already doing the work, and try "
            "small experiments in different directions before committing. There "
            "is no single correct path; the best job is the one that fits your "
            "strengths and the problems you want to spend your time on.",
        ],
    ),
    (
        "Teamwork and Community",
        [
            "AI work is rarely done alone. Teamwork contributes to success "
            "because complex systems require many kinds of expertise, and "
            "because reviewing each other's work catches mistakes early. Being "
            "generous with help, communicating clearly, and being reliable make "
            "you someone others want to work with.",
            "A supportive community accelerates your growth. Learning alongside "
            "others, sharing your projects, and asking questions openly turns a "
            "lonely climb into a shared one. Over a career, the relationships "
            "you build are often as valuable as the technical skills.",
        ],
    ),
]


def build_pdf(path: str) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", "B", 20)
    pdf.multi_cell(0, 12, "How to Build a Career in AI")
    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 11)
    pdf.multi_cell(0, 7, "A short sample guide (original placeholder text for RAG testing)")
    pdf.ln(6)

    for heading, paragraphs in SECTIONS:
        pdf.set_font("Helvetica", "B", 14)
        pdf.multi_cell(0, 9, heading)
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 11)
        for para in paragraphs:
            pdf.multi_cell(0, 6, para)
            pdf.ln(2)
        pdf.ln(3)

    pdf.output(path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    build_pdf("eBook-How-to-Build-a-Career-in-AI.pdf")

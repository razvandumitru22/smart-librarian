import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
import json

from retrieval import index_books, query_books

load_dotenv()

st.set_page_config(page_title="Smart Librarian", page_icon="📚", layout="centered")
st.title("📚 Smart Librarian")

book_summaries_dict = {
    "1984": "A chilling dystopian novel set in a world where the Party watches everyone, all the time. Winston Smith, a low-ranking member of this oppressive regime, works at the Ministry of Truth where he alters historical records. Haunted by the lies and yearning for freedom, he secretly rebels by seeking love and truth, only to face the terrifying force of the Thought Police. Themes include surveillance, censorship, psychological control, and the loss of individual freedom.",
    "The Hobbit": "Bilbo Baggins, a peace-loving hobbit, is thrust into an epic quest when the wizard Gandalf and a band of dwarves enlist his help to reclaim a stolen treasure from the fearsome dragon Smaug. Along the way, Bilbo encounters trolls, goblins, giant spiders, and Gollum, from whom he wins a mysterious magic ring. Themes include friendship, courage, personal growth, and the call to adventure.",
    "To Kill a Mockingbird": "In the racially divided American South of the 1930s, young Scout Finch comes of age as her father, Atticus, defends a black man falsely accused of raping a white woman. Through Scout's innocent perspective, the novel explores the roots of injustice, the complexity of morality, and the struggle for empathy in a prejudiced society. Themes include racial inequality, moral integrity, and the loss of innocence.",
    "The Great Gatsby": "Jay Gatsby, a mysterious millionaire with a shadowy past, throws extravagant parties in hopes of reuniting with his lost love, Daisy Buchanan. Set against the backdrop of the Roaring Twenties, the novel explores the illusion of the American Dream and the moral emptiness behind wealth and glamour. Themes include love, class, disillusionment, and the pursuit of an unattainable ideal.",
    "Brave New World": "In a technologically advanced future, society is engineered for maximum stability and pleasure—but at the cost of individuality, art, and emotional depth. Bernard Marx and others begin to question this seemingly perfect world as they encounter rebellion, exile, and tragedy. Themes include conformity, the misuse of technology, and the dangers of sacrificing humanity for comfort.",
    "Animal Farm": "After a group of farm animals overthrow their oppressive human owner, they attempt to build an egalitarian society. But power soon corrupts, and the pigs assume control, becoming as tyrannical as their predecessors. This allegorical novella satirizes the Russian Revolution and explores themes of propaganda, class struggle, betrayal, and the cyclical nature of power.",
    "Lord of the Flies": "When a plane crash leaves a group of schoolboys stranded on a deserted island, their attempts at self-governance quickly unravel into savagery and violence. The novel delves into the darkest aspects of human nature and the fragility of civilization. Themes include leadership, morality, fear, and the thin veneer of society.",
    "Fahrenheit 451": "In a future where books are outlawed and 'firemen' burn any that are found, Guy Montag begins to question his role in suppressing knowledge. His awakening leads him down a dangerous path of discovery and rebellion against a society addicted to shallow entertainment. Themes include censorship, the value of literature, critical thinking, and resistance.",
    "The Catcher in the Rye": "Holden Caulfield, a disenchanted teenager, recounts a few aimless days in New York City after being expelled from prep school. As he grapples with grief, alienation, and the perceived phoniness of the adult world, Holden searches for meaning and genuine connection. Themes include identity, adolescence, loss, and mental health.",
    "Of Mice and Men": "Set during the Great Depression, the story follows George and Lennie, two displaced laborers who dream of owning a piece of land. Their bond is tested as they struggle to find stability, facing prejudice, loneliness, and the brutal realities of their world. Themes include friendship, dreams vs. reality, and societal marginalization.",
    "Crime and Punishment": "Rodion Raskolnikov, a destitute former student in St. Petersburg, believes himself above moral law and murders a pawnbroker to test his theory. Plagued by guilt and paranoia, he is drawn into a psychological cat-and-mouse game with a shrewd investigator. Themes include morality, redemption, alienation, and the nature of justice.",
    "The Grapes of Wrath": "During the Great Depression, the Joad family is driven from their Oklahoma farm by drought and economic hardship, traveling west to California in search of work and dignity. Their journey reveals the harsh realities of poverty, exploitation, and resilience. Themes include social injustice, family unity, and the struggle for survival.",
    "Jane Eyre": "An orphaned young woman becomes a governess at Thornfield Hall, where she falls in love with the brooding master, Mr. Rochester. As dark secrets come to light, Jane must navigate love, morality, and independence in a society that seeks to limit her. Themes include love, morality, class, and self-respect.",
    "Wuthering Heights": "Set on the Yorkshire moors, the turbulent romance between Heathcliff and Catherine Earnshaw spirals into obsession, revenge, and tragedy. The multi-generational saga explores the destructive power of passion and the lingering effects of bitterness. Themes include love, revenge, fate, and the darker sides of human nature.",
    "A Tale of Two Cities": "Against the backdrop of the French Revolution, Charles Darnay, a French aristocrat, and Sydney Carton, a dissolute English lawyer, are bound by fate and love for the same woman, Lucie Manette. Their intertwined destinies culminate in sacrifice and redemption. Themes include revolution, resurrection, sacrifice, and justice.",
    "Les Misérables": "Jean Valjean, an ex-convict seeking redemption, is relentlessly pursued by the rigid Inspector Javert. Against the sweeping backdrop of 19th-century France, Valjean's life intertwines with revolutionaries, the poor, and the downtrodden. Themes include justice vs. mercy, social inequality, and the power of compassion.",
    "The Picture of Dorian Gray": "Dorian Gray, a handsome young man, remains physically unaged while his hidden portrait reflects the moral decay of his indulgent and corrupt lifestyle. As he pursues pleasure without consequence, his soul grows ever darker. Themes include vanity, moral corruption, and the nature of the soul.",
    "Moby-Dick": "Captain Ahab leads his crew aboard the Pequod on a relentless quest to hunt the great white whale, Moby Dick. Ishmael, the narrator, recounts their perilous journey, which becomes an allegory of obsession, fate, and humanity’s struggle against nature. Themes include revenge, fate, and the limits of human knowledge."
}

def get_summary_by_title(title: str) -> str:
    return book_summaries_dict.get(title, "Summary not found.")

# List of callable tools for the model
tools = [
    {
        "type": "function",
        "name": "get_summary_by_title",
        "description": "Get the summary of a book by its exact title.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Exact title of the book"}
            },
            "required": ["title"]
        },
    },
]

@st.cache_resource(show_spinner=False)
def init_app():
    # Build/refresh the vector store once per session
    index_books("./data/book_summaries.txt")
    client = OpenAI()
    return client

client = init_app()

user_query = st.text_input(
    "Type your book request:",
    value="Vreau o carte despre libertate și control social."
)

if st.button("Search"):
    with st.spinner("Searching and preparing response..."):
        try:
            # Retrieve context (include distances for debugging)
            ctx = query_books(user_query, n_results=3)

            # Debug: log all distances + similarities to console
            print("\n--- Retrieval Debug ---")
            for meta, dist in zip(ctx["metadatas"][0], ctx["distances"][0]):
                print(f"Title: {meta['title']}, Distance: {dist:.4f}, Similarity: {1 - dist:.4f}")
            print("-----------------------\n")

            # Pick top result
            top_title = ctx["metadatas"][0][0]["title"] if ctx.get("metadatas") and ctx["metadatas"][0] else None
            top_distance = ctx["distances"][0][0] if ctx.get("distances") and ctx["distances"][0] else None

            # Threshold check
            if not top_title or top_distance is None or top_distance > 1.6800:
                st.warning("I don't know.")
            else:
                # Running input list we will add over time
                input_list = [
                    {
                        "role": "user",
                        "content": (
                            f"I searched my vector DB; the best match is '{top_title}'. "
                            f"Please return its title and summary by calling get_summary_by_title."
                        ),
                    }
                ]

                # Prompt model with tools defined
                resp1 = client.responses.create(
                    model="gpt-4.1-nano",
                    tools=tools,
                    input=input_list,
                )

                input_list += resp1.output

                # Check if the model called a function
                # and extract the function call and its arguments
                function_call = None
                function_call_arguments = None
                for item in resp1.output:
                    if item.type == "function_call":
                        function_call = item
                        function_call_arguments = json.loads(item.arguments)

                # If no function call, use the top title directly
                # Otherwise, use the function call arguments to get the title
                # and retrieve the summary
                if function_call is None:
                    title = top_title
                    summary = get_summary_by_title(title)
                    st.subheader("Result")
                    st.write(f"**Title:** {title}")
                    st.write(f"**Summary:** {summary}")
                else:
                    title = function_call_arguments["title"]
                    summary = get_summary_by_title(title)
                    result = {"title": title, "summary": summary}

                    # Provide the function call results to the model
                    input_list.append({
                        "type": "function_call_output",
                        "call_id": function_call.call_id,
                        "output": json.dumps(result, ensure_ascii=False),
                    })

                    resp2 = client.responses.create(
                        model="gpt-4.1-nano",
                        instructions="Respond only with two lines:\nTitle: <title>\nSummary: <summary>",
                        tools=tools,
                        input=input_list,
                    )

                    st.subheader("Result")
                    st.text(resp2.output_text.strip())

        except Exception as e:
            st.error(f"Error: {e}")
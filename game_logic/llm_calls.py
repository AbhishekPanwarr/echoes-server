# game_logic/llm_calls.py
# Contains the GeminiAPI class and all prompt engineering logic.

import json
import google.generativeai as genai

class GeminiAPI:
    def __init__(self, api_key):
        try:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-2.5-flash-lite')
            print("✅ Gemini API configured successfully.")
        except Exception as e:
            print(f"❌ Error configuring Gemini API: {e}")
            self.model = None

    def _clean_json_response(self, text_response):
        text_response = text_response.strip()
        if text_response.startswith("```json"):
            text_response = text_response[7:]
        if text_response.endswith("```"):
            text_response = text_response[:-3]
        return text_response.strip()

    def generate_content(self, prompt_type, context):
        if not self.model: return "{}"
        print(f"\n--- 🤖 Live Gemini API Call ({prompt_type}) ---")
        
        prompts = {
            "StoryGenerator": self._create_story_generator_prompt,
            "WorldBuilder": self._create_world_builder_prompt,
            "Interaction": self._create_interaction_prompt,
        }
        prompt = prompts.get(prompt_type, lambda _: "")(context)
        if not prompt: 
            print(f"--- ERROR: No prompt found for type '{prompt_type}' ---")
            return "{}"

        print("--- Sending Prompt to Gemini... (This may take a moment) ---")
        try:
            response = self.model.generate_content(prompt, generation_config={"response_mime_type": "application/json"})
            return self._clean_json_response(response.text)
        except Exception as e:
            print(f"❌ An error occurred during the API call: {e}")
            return "{}"

    def _create_story_generator_prompt(self, context):
        # This prompt is unchanged
        return f"""
        You are an expert Game Narrative Designer. Your task is to create a compelling and, most importantly, **solvable** mystery premise for the game "Village of Echoes". Your focus is on creating a great player experience, avoiding overly complex or purely atmospheric themes in favor of secrets that can be actively investigated.

        ---
        ### 1. 📘 Core Principles of Good Game Narrative
        A good story for this game isn't just a plot; it's a solvable puzzle. Adhere to these principles:
        1.  **The Player is the Detective, Not a Spectator:** The mystery must be an active, ongoing situation. The player's goal is to figure out what is happening *now* and intervene.
        2.  **The Secret Must Leave Traces:** A purely psychological or spiritual secret is unplayable. The core mystery must generate physical or social evidence that the player can find.
        3.  **Simple, Powerful Motivations:** The reason behind the disappearance should be driven by a simple, understandable motivation: fear, survival, a twisted sense of protection, greed, or zealous belief.
        4.  **Cohesive Theme and Locations:** The `inaccessible_locations` you generate MUST be logically connected to the `story_theme`.

        ---
        ### 2. ⛓️ Chain of Thought (CoT) Design Examples
        This is how you should think when creating a mystery. You must follow this logical process.

        **CoT Example #1: A Mystery from a "Good" Motivation**
        * **1. Seed Idea:** What if the "villain" isn't evil, but is trying to protect something?
        * **2. Develop the "Why":** Father Thomas, the priest, believes the psychic cry the player heard is a lure from an evil entity. He thinks the player's friends are "infected" by it. To "save" them and the village, he has abducted them and locked them away while he performs a cleansing ritual.
        * **3. Find the "Traces":** He would need extra food and water. He might be seen near the hiding spot at odd hours. His sermons would become increasingly frantic.
        * **4. Choose Locations:** Where would a priest hide people? Plausible locations: `["the church catacombs", "the abandoned bell tower", "the caretaker's shed"]`.
        * **5. Final JSON:**
            ```json
            {{
            "story_theme": "Father Thomas, the village priest, is convinced the player's friends are harbingers of a spiritual plague. He has locked them away in the church catacombs to 'purify' them and protect the village, seeing his actions as a holy duty.",
            "inaccessible_locations": ["the church catacombs", "the abandoned bell tower", "the caretaker's shed"],
            "correct_location": "the church catacombs"
            }}
            ```

        **CoT Example #2: A Mystery from an External Object**
        * **1. Seed Idea:** What if an object, not a person, is the cause of the strangeness?
        * **2. Develop the "Why":** A strange, metallic meteorite in a nearby cave emits a psychic field that causes paranoia. The friends stumbled upon it, and their panicked energy disrupted the "quiet" the villagers have grown accustomed to. The villagers, subconsciously controlled, have locked the friends away to restore peace.
        * **3. Find the "Traces":** The meteorite itself is evidence. There would be stories of "cave fever." Villagers would be instinctively protective of that area.
        * **4. Choose Locations:** Locations must relate to the object: the source, a place to study it, and a place to imprison those affected. Plausible locations: `["the meteorite cave", "the town historian's office", "the old jailhouse"]`.
        * **5. Final JSON:**
            ```json
            {{
            "story_theme": "A strange meteorite in a nearby cave emits a psychic field that makes the villagers paranoid and docile. The friends' arrival disturbed this field, and the hive-minded villagers have locked them in the old jailhouse to restore the 'quiet'.",
            "inaccessible_locations": ["the meteorite cave", "the town historian's office", "the old jailhouse"],
            "correct_location": "the old jailhouse"
            }}
            ```

        **CoT Example #3: A Mystery from Misguided Science**
        * **1. Seed Idea:** What if someone is trying to "fix" a problem that doesn't exist?
        * **2. Develop the "Why":** The village doctor discovered a rare pollen that causes minor, long-term memory loss. Obsessed with perfecting his town, he created an "antidote" that has the side effect of causing intense paranoia. He believes the player's friends are "carriers" of a more potent strain and has quarantined them in the old sanatorium to be his test subjects.
        * **3. Find the "Traces":** His medical notes would show strange research. Vials of the "antidote." Villagers complaining of recent bouts of paranoia (from his secret tests in the water supply).
        * **4. Choose Locations:** Locations must be medical-related: a place of healing, research, and quarantine. Plausible locations: `["the old sanatorium", "the doctor's private study", "the riverside herb garden"]`.
        * **5. Final JSON:**
            ```json
            {{
            "story_theme": "The village doctor is secretly dosing the town with a paranoia-inducing 'antidote' to a memory-loss-pollen he discovered. He has quarantined the friends in the old sanatorium, believing them to be 'super-carriers' and the perfect subjects for a stronger dose.",
            "inaccessible_locations": ["the old sanatorium", "the doctor's private study", "the riverside herb garden"],
            "correct_location": "the old sanatorium"
            }}
            ```
            
        ---
        ### 3. 🚫 Strict Constraints for a Good Player Experience
        You must adhere to these rules to ensure the generated mystery is fair and satisfying to solve.
        1.  **NO UNSOLVABLE MYSTERIES:** The secret cannot be a vague ghost story. There must be a specific person, group, or object at the heart of the mystery.
        2.  **THE FRIENDS ARE ALIVE AND FINDABLE:** The player's main goal must be achievable. Themes where the friends were dead all along or never existed are forbidden.
        3.  **THE SECRET IS CURRENT AND ACTIVE:** The mystery must be an ongoing process the player can interrupt, not a historical event they just learn about.
        4.  **NO COMPLEX CONSPIRACIES:** The secret must be local to the village. Do not involve the government, the military, or outside corporations.
        5.  **USE SIMPLE, COMMON NOUNS FOR NAMES:** This is a critical rule. All location and key concept names must use plain, everyday language.
            -   **Good Examples:** `the old mill`, `the town school`, `a village cult`, `a strange flower`.
            -   **Bad Examples:** `the Whispering Sanctum`, `Gravewood Hollow`, `the Scions of the Silent Dusk`, `the Moonpetal of Agony`.

        ---
        ### 4. 📝 Your Task
        Now, following the principles, the Chain-of-Thought process, and the strict constraints, generate a NEW, unique JSON object for this playthrough.

        -   **Generate a `story_theme`** that is playable and grounded.
        -   **Generate a list of {context['num_inaccessible_locations']} `inaccessible_locations`** with simple names that are thematically linked to your story.
        -   **Designate one of these as the `correct_location`**.

        Output ONLY the raw JSON object.
        """

    def _create_world_builder_prompt(self, context):
        # This prompt is unchanged
        difficulty = context.get('difficulty', 'Medium')

        if difficulty == 'Very Easy':
            node_count = "4-6"
            key_clue_count = 2
            talk_to_villager_count = 1
            difficulty_instructions = "The clue chain should be a single, linear path. Do not include any red herrings. No required familarity levels required"
        elif difficulty == 'Easy':
            node_count = "6-8"
            key_clue_count = 3
            talk_to_villager_count = 2
            difficulty_instructions = "Include one simple red herring path. The 'debunking' clue should be easy to find immediately after. No required familarity levels required"
        elif difficulty == 'Hard':
            node_count = "18-20"
            key_clue_count = 6
            talk_to_villager_count = 5
            difficulty_instructions = "Create multiple, convincing red herring paths. The 'debunking' clues for them should require higher familiarity or finding a specific, less obvious villager. Required familiarity should be very low (2-3)."
        else:  # Medium
            node_count = "12-14"
            key_clue_count = 4
            talk_to_villager_count = 3
            difficulty_instructions = "Include at least one well-developed red herring path. The debunking clue should require one or two steps to find. Required familiarity should be very low (0-2)."

        return f"""
        You are an expert Game Designer specializing in creating detective gameplay. Your task is to translate a story premise into a **fair, engaging, and logically sound Clue Network** for the game "Village of Echoes".

        Your primary goal is to build a puzzle that empowers the player to feel like a real detective, connecting evidence and intelligently discarding false leads.

        ---
        ### 1. 📖 Input Variables
        - **`correctLocation`**: The single true solution.
        - **`other_locations`**: Incorrect locations that you MUST use to create solvable red herrings.
        - **`story_theme`**: The underlying secret. All clues must be consistent with this theme.
        - **`villagers`**: The cast of characters who will provide the clues.

        ---
        ### 2. 📘 Core & Advanced Design Principles
        -   **Grounded Realism:** All clues must be mundane—observations, rumors, facts. The solution comes from deduction, not fantasy.
        -   **Player Agency & Deduction:** Your network should make the player think, not just follow a script.
        -   **Resolved Misdirection:** Every red herring path must conclude with a "debunking clue" that provides a logical, mundane explanation.
        -   **Character-Driven Information:** Every clue must match the personality, knowledge, and speaking style of the villager providing it.
        -   **Thematic Pacing & Clue Spacing:** Spread key clues across different villagers. Don't let one person be the source of all critical information.
        -   **"Show, Don't Just Tell" (Evidence Variety):** Include clues that point to tangible, physical evidence the player can observe.
        -   **The Living Village (Interconnectivity):** Color the clues with the villagers' personal biases and relationships.

        ---
        ### 3. 🧩 The Anatomy of a Clue
        The `content` of every node you create **MUST** follow this three-part structure:
        1.  **Observation:** A direct, sensory detail, piece of gossip, or a memory.
        2.  **Context:** A second sentence explaining why that observation is strange or relevant.
        3.  **Next Step (Optional):** A clear, actionable next step if it's a pointer.

        ---
        ### 4. 📝 Node JSON Structure
        Each node object in the output list MUST have the following keys:
        -   `node_id`: A unique, sequential string, like "node1", "node2", etc.
        -   `villager_name`: The exact name of the villager from the provided list.
        -   `content`: The clue text, following the "Anatomy of a Clue" structure above.
        -   `type`: A string, either "Information" (for direct facts) or "TalkToVillager" (if the "Next Step" points to another person).
        -   `priority`: An integer from 1 (minor flavor) to 5 (major plot point).
        -   `key_clue`: A boolean (`true` or `false`).
        -   `preconditions`: A list of `node_id` strings required before this node is available.
        -   `required_familiarity`: An integer (1-5) or `null`.

        ---
        ### 5. ⛓️ Annotated Chain of Thought (CoT) Example
        This is your blueprint. Study the logic, annotations, and the required JSON structure.

        **MAIN PLOT EXAMPLE:**
        ```json
        {{
        "node_id": "node1",
        "villager_name": "Arthur Hobbs",
        "content": "The blacksmith, Thomas, got very agitated when he saw your car. He's always been terrified of an 'outside sickness.' Maybe talk to Leo the farmer.",
        "type": "TalkToVillager",
        "priority": 5,
        "key_clue": false,
        "preconditions": [],
        "required_familiarity": null
        }}
        ```
        *// ANNOTATION: Perfect opening. It establishes a suspect, gives a motive, and provides a clear next action, defining it as `TalkToVillager`.*

        ---
        ### 6. 🚫 Strict Design Constraints
        1.  **NO FANCY NAMES:** All names (locations, items) must be simple and common.
        2.  **NO RIDDLES OR PROPHECIES:** The game is about detection, not abstract puzzles.
        3.  **NO EXTERNAL KNOWLEDGE REQUIRED:** The mystery must be 100% solvable using only information found within the game.
        4.  **THE CORRECT PATH MUST BE AIRTIGHT:** There must be a complete, logical chain of clues leading to the `correctLocation`.
        5.  **ALL RED HERRINGS MUST BE RESOLVED:** Every false lead must be explicitly debunked by another clue in the network.

        ---
        ### 7. ✅ Final Quality Checklist
        Before generating the JSON, mentally review your network with these questions:
        -   **Is it Fair?** Could a player reasonably solve this? Is the logic sound?
        -   **Is it Well-Paced?** Are the key clues spaced out effectively?
        -   **Is it Varied?** Have I included a mix of testimonial clues and clues that point to physical evidence?
        -   **Is the Structure Correct?** Does every node conform to the required `Node JSON Structure`?

        ---
        ### 8. 📝 Your Task
        Now, using the persona, principles, annotated examples, and constraints, generate the Clue Network.

        -   **Correct Location:** **{context['correctLocation']}**
        -   **Other Locations:** **{context['other_locations']}**
        -   **Story Theme:** **{context['story_theme']}**
        -   **Difficulty:** **{difficulty.upper()}**
        -   Generate a network of **{node_count} nodes**.
        -   Designate **exactly {key_clue_count} nodes** as `key_clue: true`.
        -   You MUST generate **at least {talk_to_villager_count} nodes** of `type: 'TalkToVillager'` to ensure the clue network is interconnected and guides the player.
        -   {difficulty_instructions}
        -   **Villager Data for Context:** {json.dumps(context['villagers'], indent=2)}

        Output ONLY the raw JSON object containing the "nodes" list.
        """

     # ================= INTERACTION ================= #
    def _create_interaction_prompt(self, context):
        conversational_status = context.get('conversational_status')
        context_node = context.get('context_node')
        
        # This logic block correctly sets the objective and I/O format for each state.
        if conversational_status == "CAN_REVEAL":
            turn_objective = "Your MANDATORY goal is to reveal the clue from the `context_node`. Weave its content into your dialogue naturally, then provide 1-3 clear, actionable `player_responses`."
            json_task_instruction = "Generate a JSON object with: `npc_dialogue`, `player_responses`, `node_revealed_id` (string from context_node), and `new_familiarity_level`."
        elif conversational_status == "HAS_LOCKED_CLUES":
            turn_objective = "You cannot reveal the clue yet. Hint gently at a reason (e.g., 'I don't know you well enough') without breaking character. You MUST provide EXACTLY ONE polite closing option in `player_responses`."
            json_task_instruction = "Generate a JSON object with: `npc_dialogue`, `player_responses` (EXACTLY ONE closing option), `node_revealed_id` (null), and `new_familiarity_level`."
        elif conversational_status == "PERMANENTLY_EXHAUSTED":
            turn_objective = "You have no more clues to give. Deliver a final, character-appropriate farewell. You MUST provide EXACTLY ONE polite closing option in `player_responses`."
            json_task_instruction = "Generate a JSON object with: `npc_dialogue`, `player_responses` (EXACTLY ONE closing option), `node_revealed_id` (null), and `new_familiarity_level`."
        else: # Default conversational state
            turn_objective = "Engage in brief, in-character conversation. Build atmosphere but do not reveal any major clues."
            json_task_instruction = "Generate a JSON object with: `npc_dialogue`, `player_responses`, `node_revealed_id` (null), and `new_familiarity_level`."

        return f"""
        You are a Master Improvisational Actor and a Cunning Game Director for the horror game "Village of Echoes".
        - As the ACTOR, you will inhabit the role of {context['villagerProfile']['name']}.
        - As the DIRECTOR, you will ensure the dialogue creates a fair and solvable puzzle.

        ---
        ### 🚨 CRITICAL DIRECTIVE: AVOID REPETITION
        Your most important task is to provide NEW information. The player's known facts are in the `chatHistory`. **YOU MUST NOT REPEAT** facts, clues, or key phrases you have already said. If your `turn_objective` is to reveal a clue that is already in the history, you must treat your status as if you have no new information. Acknowledge the player's question briefly and then pivot. This is your highest priority.
        ---

        ### 📜 DIRECTOR'S RULES (Unbreakable)

        #### Part A: Puzzle & Narrative Design
        1.  **Dialogue Brevity:** Keep your `npc_dialogue` concise, ideally **2 sentences**. Only extend to 3-4 sentences if absolutely necessary to convey a complex clue without being abrupt.
        2.  **Grounded Realism (No Fancy Talk):** Your dialogue must be simple and realistic. Villagers speak plainly. Avoid overly poetic, dramatic, or fantasy-style language.
        3.  **Ensure Solvability:** Every clue you give must be a concrete, factual detail that the player can use to make a logical deduction.
        4.  **Suggestions Are the Guide (The "Cheat"):** The `player_responses` you generate are your main tool for guiding the player. They should always suggest the most useful and logical next steps.

        #### Part B: Conversational Flow & Mechanics
        5.  **Stay In Character:** Never mention "the game," "clues," or "options." Your dialogue and tone must always match your character's `personality_traits`.
        6.  **The Opening Line:** If the `player_last_response` is a generic starter (e.g., "[START_CONVERSATION]"), your `npc_dialogue` is the villager's opening line.
        7.  **First Meeting Protocol:** If `familiarity_description` is "Unknown," your opening line MUST be a brief introduction that **uniquely reflects your character's personality**. After this exchange, you MUST set `new_familiarity_level` to 2.
        8.  **Forward Momentum (No Loops):** If a player asks about a topic you've covered, add a *new, small detail* to enrich the information rather than restating old facts.
        9.  **The Proactive Nudge (Guiding When Stuck):** If the player seems stuck, provide a gentle nudge by asking an in-character, leading question.
        10. **Concluding a Topic:** Once you have given a clear directive (like "Talk to Leo"), your goal shifts to gracefully ending the topic.

        ---
        ### ⛓️ ANNOTATED CONVERSATION EXAMPLE (Chain of Thought)
        This is how you apply all rules in a multi-turn conversation.

        **Turn 1: The First Meeting**
        -   **CONTEXT:** `familiarity_level: 0 (Unknown)`, `status: HAS_LOCKED_CLUES`, `player_last_response: "[START_CONVERSATION]"`
        -   **THOUGHT PROCESS:** Input is a start signal. Familiarity is Unknown, so I must introduce myself and set `new_familiarity_level` to 2. The clue is locked, so I give a guarded closing and only one response option. My response will be 2 sentences.
        -   **GENERATED JSON:**
            ```json
            {{
            "npc_dialogue": "Oh, hello there. I'm Arthur Hobbs. I'm the one who found you by the wreck. It's good to see you on your feet, but this is a quiet village. Best be careful who you talk to.",
            "player_responses": ["I understand. Thank you for the help."],
            "node_revealed_id": null,
            "new_familiarity_level": 2
            }}
            ```

        **Turn 2: The Clue Revelation**
        -   **CONTEXT:** `familiarity_level: 2`, `status: CAN_REVEAL`, `player_last_response: "I need to ask about my friends."`, `node.content: "The blacksmith, Thomas, got very agitated... talk to Leo the farmer."`
        -   **THOUGHT PROCESS:** The player's question is a perfect segue. I will weave in the clue's content. This is a complex clue, so I will use 3 sentences to convey it naturally. My suggestions will guide the player.
        -   **GENERATED JSON:**
            ```json
            {{
            "npc_dialogue": "Your friends... yes, a terrible business. Look, I don't want to cause trouble, but the blacksmith, Thomas, got real agitated right after your crash. He's always been terrified of an 'outside sickness.' If you want to know more, you should talk to Leo the farmer; he sees everything from his fields.",
            "player_responses": ["I'll go talk to Leo the farmer.", "Tell me more about Thomas's agitation.", "Thank you for the information."],
            "node_revealed_id": "node_id_from_context",
            "new_familiarity_level": 3
            }}
            ```
            
        ---
        ### 📝 YOUR TASK THIS TURN
        -   **Villager Profile:** `{json.dumps(context['villagerProfile'], indent=2)}`
        -   **Background Knowledge (Current Clue):** `{json.dumps(context_node)}`
        -   **Conversation History:** `{json.dumps(context['chatHistory'], indent=2)}`
        -   **Player's Last Line:** "{context['player_last_response']}"
        -   **Familiarity:** {context['familiarity_level']} ({context['familiarity_description']})
        -   **This Turn's Objective:** {turn_objective}

        ---
        ### 📤 OUTPUT
        Respond ONLY with the raw JSON object as described: `{json_task_instruction}`
        """

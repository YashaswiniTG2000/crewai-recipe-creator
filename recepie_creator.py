from crewai import Agent, Task, Crew, LLM

# Load Ollama LLM
llm = LLM(
    model="ollama/llama3.2:latest",  # Make sure llama3.2 is pulled in Ollama
    base_url="http://localhost:11434"
)

# --- Step 1: Agents ---
ingredient_finder = Agent(
    role="Ingredient Finder",
    goal="Find the main ingredients needed for the recipe.",
    backstory="You are skilled at choosing common, affordable, and healthy ingredients.",
    llm=llm,
    llm_provider="ollama",
    verbose=True
)

recipe_writer = Agent(
    role="Recipe Writer",
    goal="Create a step-by-step cooking recipe using the ingredients.",
    backstory="You are a creative chef who explains recipes in simple, beginner-friendly steps.",
    llm=llm,
    llm_provider="ollama",
    verbose=True
)

health_checker = Agent(
    role="Health Checker",
    goal="Check if the recipe is healthy and balanced, and suggest any improvements.",
    backstory="You are a nutritionist ensuring meals are balanced and healthy.",
    llm=llm,
    llm_provider="ollama",
    verbose=True
)

print("✅ Agents ready.")

# --- Step 2: Tasks ---
task1 = Task(
    description="Find a list of main ingredients for a simple healthy dinner.",
    expected_output="List of 6–8 ingredients.",
    agent=ingredient_finder
)

task2 = Task(
    description="Write a beginner-friendly step-by-step recipe using the ingredients.",
    expected_output="Full cooking recipe in 5–6 steps.",
    agent=recipe_writer
)

task3 = Task(
    description="Analyze the recipe and provide a short nutrition/health summary.",
    expected_output="Health check + suggestions for balance.",
    agent=health_checker
)

print("✅ Tasks ready.")

# --- Step 3: Crew ---
crew = Crew(
    agents=[ingredient_finder, recipe_writer, health_checker],
    tasks=[task1, task2, task3],
    llm=llm,
    llm_provider="ollama",
    process="sequential",
    verbose=True
)

# --- Step 4: Run Crew ---
print("\n🚀 Running Recipe Creator Crew...\n")
result = crew.kickoff()

print("\n🎉 Final Recipe Output:\n")
print(result)

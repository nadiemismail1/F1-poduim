"""
Intent set (brief sections 1.a and 2.a): 8 question types + podium prediction + out of scope = 10 intents.

| intent                  | brief row                | templates                                              |
|-------------------------|--------------------------|--------------------------------------------------------|
| driver_performance      | Driver performance       | driver_stats                                           |
| constructor_performance | Constructor performance  | constructor_stats, constructor_reliability             |
| head_to_head            | Head-to-head             | h2h_teammates (falls back to h2h_all_races)            |
| race_facts              | Race and circuit facts   | race_podium, circuit_profile, circuit_winners          |
| qualifying_grid         | Qualifying and grid      | driver_qualifying, race_qualifying, grid_gains, season_poles |
| pit_stops               | Pit stops and strategy   | race_fastest_pitstops, race_pitstop_summary, driver_pitstops, season_team_pitstops |
| season_history          | Season and history       | season_driver_standings, season_constructor_standings, season_overview, team_changes |
| driver_profile          | (our extra intent)       | driver_bio, driver_teammates                           |
| podium_prediction       | prediction path (sec. 4) | MS1 model + pre_race_* templates                       |
| out_of_scope            | refusal                  | none                                                   |

EXAMPLES are the phrasings the classifiers are BUILT from (rule patterns were written from them and the
embedding classifier embeds them once). The labelled evaluation set (eval/intent_testset.csv) is written
separately with different wording.
"""

INTENTS = {
    'driver_performance': "Results of one driver: wins, podiums, points, starts, average or best finish, "
                          "for a season, a range of seasons, a circuit, a Grand Prix or the whole career.",
    'constructor_performance': "Results of one team/constructor: points, wins, podiums, one-two finishes, or its "
                               "reliability / retirements / finishing rate over a period.",
    'head_to_head': "Compare two drivers directly: who finished ahead more often, especially as team-mates.",
    'race_facts': "Facts about one race or circuit: who won, the podium, how many races a circuit hosted, where a "
                  "circuit is, who won most at a circuit.",
    'qualifying_grid': "Qualifying and starting grid: pole positions, front rows, Q3 appearances, qualifying "
                       "order of a race, places gained from grid to finish.",
    'pit_stops': "Pit stops: fastest stops in a race, number of stops per driver, average stops or stop times "
                 "of a driver or team.",
    'season_history': "Whole-season or history questions: championship points leader, constructors' standings, "
                      "number of drivers/races/teams in a season, drivers who changed teams between seasons.",
    'driver_profile': "Who a driver is: nationality, age/date of birth, car number, code, teams driven for, "
                      "team-mates.",
    'podium_prediction': "Predict whether a driver will finish on the podium in a race (the Milestone 1 model), "
                         "possibly with pre-race information such as grid slot or qualifying gap.",
    'out_of_scope': "Anything the F1 knowledge graph cannot answer: not about Formula 1, or about data the graph "
                    "does not hold (weather, tyres, lap times, sprint races, salaries, opinions, news, rules).",
}

EXAMPLES = {
    'driver_performance': [
        "How many wins did Hamilton have at Silverstone before 2020?",
        "How many podiums did Leclerc get in 2022?",
        "How many points did Verstappen score in 2021?",
        "What is Alonso's average finishing position at Monaco?",
        "How many career podiums does Sebastian Vettel have?",
        "How many races has Norris started?",
        "Best result of Albon in 2020",
        "How did Sainz perform in 2023?",
        "Number of victories for Rosberg in 2016",
        "Total career points of Kimi Raikkonen",
        "How many times did Bottas win between 2017 and 2021?",
        "Russell's results at the British Grand Prix",
    ],
    'constructor_performance': [
        "How reliable was Williams between 2014 and 2021?",
        "How many points did Red Bull score in 2023?",
        "How many wins did Ferrari get in 2022?",
        "How many one-two finishes did Mercedes have in 2015?",
        "What was McLaren's finishing rate from 2015 to 2017?",
        "How many mechanical retirements did Renault have since 2016?",
        "Haas points total in 2018",
        "Podiums for Aston Martin in 2023",
        "How many races did Toro Rosso finish in 2019?",
        "What were the most common retirement causes for Sauber in 2014?",
    ],
    'head_to_head': [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?",
        "Compare Hamilton and Bottas as team-mates",
        "Hamilton vs Rosberg head to head",
        "Did Leclerc beat Sainz more often at Ferrari?",
        "Verstappen versus Perez in 2022",
        "Who came out on top between Vettel and Webber at Red Bull?",
        "How often did Alonso finish in front of Massa?",
        "Head-to-head record of Russell against Hamilton",
        "Ocon or Gasly, who was ahead more in 2023?",
    ],
    'race_facts': [
        "Who won the 2019 German Grand Prix?",
        "Who was on the podium at the 2021 Abu Dhabi Grand Prix?",
        "How many races have been held at Monza?",
        "Where is the Circuit of the Americas located?",
        "Which country is Suzuka in?",
        "Who has won the most races at Silverstone?",
        "Top three finishers of the 2008 Brazilian Grand Prix",
        "Winner of the 2023 Monaco Grand Prix",
        "When was the first race at Bahrain?",
        "Which races took place at Imola?",
    ],
    'qualifying_grid': [
        "Which driver gained the most places from the grid at Monza in 2021?",
        "How many pole positions did Hamilton get in 2019?",
        "Who took pole at the 2022 Belgian Grand Prix?",
        "How many times did Norris reach Q3 in 2023?",
        "Who had the most poles in 2023?",
        "What is Leclerc's average qualifying position in 2022?",
        "Who started on the front row at the 2020 Turkish Grand Prix?",
        "Who climbed the most positions in the 2016 Brazilian Grand Prix?",
        "Qualifying results of the 2021 Italian Grand Prix",
        "Front row starts for Vettel in 2011",
    ],
    'pit_stops': [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
        "How many pit stops did each driver make at the 2022 Bahrain Grand Prix?",
        "Average number of stops per driver at the 2019 Monaco Grand Prix",
        "How many times did Verstappen pit in 2023?",
        "Which team had the quickest pit stops in 2021?",
        "What was Hamilton's fastest pit stop in 2020?",
        "Average pit lane time of Red Bull in 2022",
        "Who made the most stops in the 2016 Chinese Grand Prix?",
    ],
    'season_history': [
        "Which drivers changed teams between 2020 and 2021?",
        "Who led the championship in 2021?",
        "Who scored the most points in 2012?",
        "How many drivers raced in 2024?",
        "Which constructor scored the most points in 2010?",
        "How many races were held in 2016?",
        "Who switched teams from 2018 to 2019?",
        "Top of the drivers' standings in 1998",
        "How many teams took part in the 2005 season?",
    ],
    'driver_profile': [
        "What nationality is Max Verstappen?",
        "When was Charles Leclerc born?",
        "Which teams has Fernando Alonso driven for?",
        "Who were Ricciardo's team-mates in 2019?",
        "What is Lando Norris's car number?",
        "What is Hamilton's driver code?",
        "How old is Oscar Piastri?",
        "Tell me about Michael Schumacher",
        "Who was Senna's team-mate at McLaren?",
    ],
    'podium_prediction': [
        "Predict Norris at the 2024 Miami Grand Prix",
        "Will Leclerc finish on the podium at Monaco 2024?",
        "What are Hamilton's chances of a podium if he starts third at Silverstone?",
        "Podium probability for Piastri starting from pole at the 2024 Italian Grand Prix",
        "Can Sainz get a top three finish from P5 at the 2023 Singapore Grand Prix?",
        "Run the podium model for Russell at the 2024 Austrian Grand Prix",
        "Is Verstappen likely to finish top 3 if he starts 10th?",
        "Predict whether Alonso makes the podium in Bahrain 2023 from the second row",
    ],
    'out_of_scope': [
        "What will the weather be at the next race?",
        "Which tyre compound did Hamilton use in Monaco 2019?",
        "What was the fastest lap time at Spa in 2020?",
        "How much does Verstappen earn?",
        "Who won the 2022 sprint race in Brazil?",
        "Give me a recipe for pasta",
        "Who won the football World Cup in 2018?",
        "What engine does Williams use?",
        "Why did Hamilton crash in 2021?",
        "What is the capital of France?",
        "How fast is a Formula 1 car?",
        "Write me a poem about racing",
    ],
}

# ---------------------------------------------------------------------- refusal / clarification texts
OUT_OF_SCOPE_MESSAGE = ("Sorry, I don't have the knowledge to answer that. I can only answer questions that the "
                        "Formula 1 knowledge graph (World Championship results 1950-2024: drivers, constructors, "
                        "circuits, races, qualifying and pit stops) can answer, and run the podium-prediction model.")
REPHRASE_MESSAGE = ("I'm not sure what you are asking. Could you rephrase it? For example: \"How many podiums "
                    "did Leclerc get in 2022?\", \"Who won the 2019 German Grand Prix?\" or \"Predict Norris at "
                    "the 2024 Miami Grand Prix\".")

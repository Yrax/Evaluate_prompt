import { openai } from "@ai-sdk/openai";
import { streamText } from "ai";
import { Factuality, Levenshtein } from "autoevals";
import { evalite } from "evalite";
import { traceAISDKModel } from "evalite/ai-sdk";

evalite("Test Capitals", {
  data: async () => [
    {
      input: `
        (Rugby) 52 matches, 9 stades, 7 villes ... Découvrez la carte de la Coupe du monde 2027 de rugby en Australie\n(Football) Ligue 1 : des «violences inacceptables», la ministre des Sports réagit aux agressions sur Moffi et Boga\n(Rugby) Coupe du monde de rugby 2027 : le XV de France hérite d'un groupe très abordable\nLigue 1 : insultes, arrêts de travail... À Nice, le club s'enfonce dans la crise après une descente musclée de ses supporters\n(Rugby) Coupe du monde de rugby 2027 : un choc Australie-Nouvelle-Zélande au premier tour... Découvrez le tirage complet des groupes\n(Football) «Sécurité défaillante, séquelles psychologiques et physiques»... les joueurs de Nice réagissent aux «graves» incidents dans un communiqué\n(Rugby) Coupe du monde de rugby 2027 : horizon dégagé jusqu'au dernier carré pour les Bleus\n(Football) «Des joueurs se sont fait taper» : Haise explique son choix de rester à l'OGC Nice... et égratigne les dirigeants\n(Football) Ligue 1 : Terem Moffi et Jérémie Boga ne veulent plus jouer pour Nice après leur agression\n(Rugby) Coupe du monde de rugby 2027 : pourquoi le tirage au sort a-t-il eu lieu deux ans avant la compétition ?\n(Rugby) 1er tour «facile», 8e et 1/4 de finale abordables... Le parcours théorique du XV de France à la Coupe du monde de rugby 2027      
      `,
      expected: `
        🏉 Coupe du Monde Rugby 2027 : Tirage favorable pour les Bleus, Australie-NZ en choc, Ligue 1 sous tension  
      `,
    },
  ],
  task: async (input) => {
    const result = streamText({
      model: traceAISDKModel(openai("gpt-4o-mini")),
      system: `
        ### INSTRUCTIONS ##

        Agi comme un génie marketing et génère un objet de mail pour ma newsletter sportive matinale.
        Voici les consignes à respecter pour l'objet du mail :

        - il doit être en français
        - il ne doit pas contenir plus de 100 caractères
        - il doit résumer parfaitement le contenu de ma newsletter
        - il doit prendre les 3 informations les plus importantes
        - il doit mettre les sujets en avant
        - il doit faire une phrase
        - il doit être attrayant
        - il ne doit pas contenir de point d'exclamation
        - il doit débuter par un emoji reflétant le premier sport évoqué

        Retourne uniquement l'objet de mail généré et rien d'autre.

        ### CONTEXT ###
      `,
      prompt: input,
    });

    return await result.text;
  },
  scorers: [Factuality, Levenshtein],
});
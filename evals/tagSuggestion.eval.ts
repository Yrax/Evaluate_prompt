import { openai } from "@ai-sdk/openai";
import { streamText } from "ai";
import { Factuality, Levenshtein, AnswerSimilarity, AnswerCorrectness } from "autoevals";
import { evalite } from "evalite";
import { traceAISDKModel } from "evalite/ai-sdk";

evalite("Test Capitals", {
  data: async () => [
    {
      input: `
        https://fr.news.yahoo.com/sport/psg-flamengo-course-au-petit-095251252.html
      `,
      expected: `
        Voici une liste de 10 tags SEO pour l'URL de votre article :

        1. PSG
        2. Flamengo
        3. Football
        4. Champions League
        5. Transferts
        6. Sport
        7. Actualités sportives
        8. Matchs de football
        9. Ligue 1
        10. Compétitions internationales

        Ces tags devraient aider à améliorer la visibilité de votre article sur les moteurs de recherche.
      `,
    },
    {
      input: `
        https://www.jeuxvideo.com/news/2052364/les-5-jeux-a-faire-dans-le-xbox-game-pass.htm
      `,
      expected: `
        Voici une liste de 10 tags que tu peux envisager pour l'URL de ton article sur les jeux à faire dans le Xbox Game Pass :

        1. Xbox Game Pass
        2. Meilleurs jeux
        3. Jeux vidéo
        4. Jeux à essayer
        5. Gaming
        6. Actualités jeux vidéo
        7. Critiques de jeux
        8. Jeux multijoueurs
        9. Xbox
        10. Abonnement de jeux

        Ces tags devraient aider à améliorer la visibilité et le référencement de ton article.
      `,
    },
  ],
  task: async (input) => {
    const result = streamText({
      model: traceAISDKModel(openai("gpt-4o-mini")),
      system: `
        En tant qu'expert SEO, propose moi une liste de 10 tags pour l'url de mon article.
      `,
      prompt: input,
    });

    return await result.text;
  },
  scorers: [Factuality, Levenshtein, AnswerCorrectness, AnswerSimilarity],
});
import { openai } from "@ai-sdk/openai";
import { streamText } from "ai";
import { Factuality, Levenshtein } from "autoevals";
import { evalite } from "evalite";
import { traceAISDKModel } from "evalite/ai-sdk";

evalite("Test Capitals", {
  data: async () => [
    {
      input: `
        Que se passe-t-il en cas de rejet du budget de la Sécurité sociale à l'Assemblée ?\nLe choc émotionnel reconnu comme accident du travail : des conséquences significatives pour les employeurs\nEst-ce que supprimer les feux rouges, les lignes blanches et les panneaux améliorerait la Sécurité routière comme l'affirme Louis Sarkozy ?\nCondamnation de Christophe Gleizes en Algérie: «profonde inquiétude» d'Emmanuel Macron qui promet d'agir pour «sa libération»\nIran : le niveau d'eau des barrages de Téhéran à moitié vide à cause de la sécheresse\nSondage : Sébastien Lecornu rechute lourdement dans l'opinion\nMunicipales 2026 : l'ancienne légende du rugby Serge Blanco annonce sa candidature à Biarritz\nMoins de visites, destinations plus restreintes : où Vladimir Poutine a-t-il voyagé depuis le début de la guerre en Ukraine ?\n«Je m'y rendrai» : Nuñez confirme son souhait d'aller en Algérie malgré la condamnation de Christophe Gleizes\nThermostats : le gouvernement va reporter à 2030 l'obligation d'installation dans les logements
      `,
      expected: `
        Choc émotionnel au travail, budget Sécurité sociale rejeté, et sécurité routière sans feux rouges : enjeux cruciaux.
      `,
    },
  ],
  task: async (input) => {
    const result = streamText({
      model: traceAISDKModel(openai("gpt-4o-mini")),
      system: `
        ### INSTRUCTIONS ##

        Agis comme un génie marketing et génère un objet de mail pour ma newsletter.
        Voici les consignes à respecter pour l'objet du mail :

        - il doit être en français
        - il ne doit pas contenir plus de 100 caractères
        - il doit résumer parfaitement le contenu de ma newsletter
        - il doit prendre les 3 informations les plus importantes
        - il doit mettre les sujets en avant
        - il doit faire une phrase
        - il doit être attrayant
        - il ne doit pas contenir de point d'exclamation
        - ajoute de l'urgence sans ajouter de notion de temporalité ni d'adjectif trop enthousiaste

        Retourne uniquement l'objet de mail généré et rien d'autre.


        ### CONTEXT ###
      `,
      prompt: input,
    });

    return await result.text;
  },
  scorers: [Factuality, Levenshtein],
});
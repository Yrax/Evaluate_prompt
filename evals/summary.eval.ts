import { openai } from "@ai-sdk/openai";
import { streamText } from "ai";
import { Factuality, Levenshtein, AnswerCorrectness, AnswerSimilarity } from "autoevals";
import { evalite } from "evalite";
import { traceAISDKModel } from "evalite/ai-sdk";

evalite("Test Capitals", {
  data: async () => [
    {
      input: `
        1. Tell Me About Yourself
        Answer: "I'm an experienced marketing professional with a passion for data-driven strategies. In my previous role at Company X, I increased website traffic by 30% through SEO optimization."

        2. What Are Your Strengths and Weaknesses?
        Answer: "One of my strengths is my ability to adapt to new technologies quickly. As for weaknesses, I used to struggle with public speaking, but I joined a Toastmasters club to improve. Now, I confidently present in front of large audiences."
      `,
      expected: `
        Résumé de l'interview :

        Le thème général de l'interview est une discussion sur les compétences et expériences professionnelles d'un spécialiste en marketing. Les intervenants sont l'intervieweur et le candidat, un professionnel du marketing.
        
        Le candidat se présente comme un expert en marketing passionné par les stratégies basées sur les données. Il mentionne avoir augmenté le trafic du site web de 30 % grâce à l'optimisation SEO dans son précédent poste chez Company X. Il décrit ses forces, notamment sa capacité à s'adapter rapidement aux nouvelles technologies, et admet une faiblesse passée en prise de parole en public, qu'il a surmontée en rejoignant un club Toastmasters.

        Phrases clefs de l'interview : 3

        - "I'm an experienced marketing professional with a passion for data-driven strategies."
        - "I increased website traffic by 30% through SEO optimization."
        - "I used to struggle with public speaking, but I joined a Toastmasters club to improve."
        
        Traduction française :

        1. Parlez-moi de vous
        Réponse : "Je suis un professionnel du marketing expérimenté avec une passion pour les stratégies basées sur les données. Dans mon précédent rôle chez Company X, j'ai augmenté le trafic du site web de 30 % grâce à l'optimisation SEO."

        2. Quelles sont vos forces et faiblesses ?
        Réponse : "Une de mes forces est ma capacité à m'adapter rapidement aux nouvelles technologies. Quant à mes faiblesses, j'avais du mal à parler en public, mais j'ai rejoint un club Toastmasters pour m'améliorer. Maintenant, je présente avec confiance devant de grands publics."      `,
    },
    {
      input: `
        speaker_0: (musique de fond) 

        speaker_1: Quand je fais de la purée Mousline, je suis sûre que tout le monde est content. Et voilà de la purée Mousline ! Mmmh. 

        speaker_2: Cette entêtante ritournelle, bien ancrée dans nos mémoires depuis la fin des années soixante-dix, est indissociable de la marque de purée déshydratée. 

        speaker_3: Vous écoutez C'est pas nouveau, le podcast du particulier qui retrace l'histoire d'un produit iconique de notre quotidien. 

        speaker_2: L'histoire de Mousline débute en 1963, lorsque le groupe suisse Nestlé décide de lancer sous la marque Maggi une purée de pommes de terre en flocons. À cette époque, les femmes commencent à travailler, mais elles conservent encore l'exclusivité des tâches ménagères. Mousline veut les libérer de la corvée d'épluchage pour leur faire gagner du temps en simplifiant ainsi la préparation des repas. Il suffit désormais de verser le contenu d'un sachet dans de l'eau et du lait portés à ébullition pour réussir une purée en quelques minutes. Reste à ajouter une noix de beurre et le tour est joué. Le succès est immédiat. En 1967, Nestlé décide donc de consacrer une usine à Mousline dans la Somme. La purée se compose de trois variétés de pommes de terre : la Bintje, l'Astérix et la Fontane, cultivées à quelques dizaines de kilomètres du lieu de production. Un choix stratégique, car il en faut cinq kilos pour faire un kilo de purée Mousline. Pour s'installer durablement dans les placards des Français, la marque est judicieusement soutenue par des publicités télévisées. La plus connue apparaît sur les écrans en 1979. Elle est inspirée d'un air de la comédie musicale La mélodie du bonheur. Elle y présente une mère de famille qui sert la fameuse purée à ses enfants tout en entonnant... 

        speaker_1: Quand je fais de la purée Mousline, je suis sûre que tout le monde est content. Et voilà de la purée Mousline ! 

        speaker_2: Le réalisateur Jean-Paul Rappeneau, à qui l'on doit entre autres Cyrano de Bergerac et Les Hussards sur le toit, revisite en 1986 La Belle et la Bête pour le compte de Mousline. Mais Nestlé décide de se séparer de la marque en 2022 et la cède à un fonds d'investissement français. Le récent propriétaire compte donner un nouvel élan à sa purée en flocons. Le logo est changé en 2024, mais il reste parfaitement reconnaissable. L'usine picarde, qui a été conservée, est modernisée pour améliorer l'efficacité de la production. La recette est désormais expurgée de tout additif pour ne proposer que des ingrédients naturels. Des pommes de terre bien évidemment, mais aussi du curcuma pour la couleur et des extraits de romarin pour le goût. 

        speaker_1: Il y a du bonheur dans l'air. 

        speaker_3: Merci d'avoir écouté C'est pas nouveau, un podcast animé par Benoît Henry, journaliste au Particuliers. Vous pouvez retrouver l'ensemble des épisodes sur Figaro Radio et sur toutes les plateformes d'écoute.
      `,
      expected: `
        Résumé de l'interview :

        L'interview porte sur l'histoire de la purée Mousline, un produit iconique de la marque Maggi, appartenant initialement au groupe Nestlé. Les intervenants incluent plusieurs speakers anonymes et Benoît Henry, journaliste au Particuliers, qui anime le podcast "C'est pas nouveau".

        L'interview retrace l'évolution de Mousline depuis sa création en 1963, soulignant son impact sur la vie quotidienne des ménagères en simplifiant la préparation des repas. Le succès de la purée est attribué à sa simplicité d'utilisation et à une campagne publicitaire mémorable lancée en 1979. En 2022, la marque est vendue à un fonds d'investissement français, qui modernise l'usine et améliore la recette en éliminant les additifs. Le podcast conclut en remerciant les auditeurs et en les invitant à découvrir d'autres épisodes.

        Phrases clefs de l'interview : (5)

        - "Quand je fais de la purée Mousline, je suis sûre que tout le monde est content."
        - "Cette entêtante ritournelle, bien ancrée dans nos mémoires depuis la fin des années soixante-dix, est indissociable de la marque de purée déshydratée."
        - "L'histoire de Mousline débute en 1963, lorsque le groupe suisse Nestlé décide de lancer sous la marque Maggi une purée de pommes de terre en flocons."
        - "Le récent propriétaire compte donner un nouvel élan à sa purée en flocons."
        - "Merci d'avoir écouté C'est pas nouveau, un podcast animé par Benoît Henry, journaliste au Particuliers."
      `,
    },
  ],
  task: async (input) => {
    const result = streamText({
      model: traceAISDKModel(openai("gpt-4o-mini")),
      system: `
        J'ai besoin d'avoir toutes les infos que je te demande en une seule réponse :

        Fait moi un résumé de l'interview ci-dessous en me donnant après ton résumé, les phrases clefs c'est-à-dire les phrases marquante de cet interview et une traduction de l'interview seulement sous certaines conditions :
        Je veux que ce soit sous la forme suivante :

        'Résumé de l'interview : (retour à la ligne)" qui contient 2 paragraphes sans faire de titres aux paragraphes différents :

        Le thème général de l'interview et la liste des intervenants 
        Le résumé de l'interview

        'Phrases clefs de l'interview : (nombre de phrases clefs) (retour à la ligne)' Les phrases clefs de l'interview qui devront être dans la langue d'origine de l'interview.

        Si l'interview est en français, 
        ne fais rien

        Si l'interview n'est pas en français,
        'Traduction française : (retour à la ligne)' et fait une traduction en français de l'interview ayant la même forme que l'original

        Je veux aussi que les titres soit sans liste à puce sauf pour les phrases clefs.

        Voici l'interview :
      `,
      prompt: input,
    });

    return await result.text;
  },
  scorers: [Factuality, Levenshtein, AnswerCorrectness, AnswerSimilarity],
});
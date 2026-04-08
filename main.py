import os
import warnings
warnings.filterwarnings("ignore", message="Core Pydantic V1 functionality isn't compatible")

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()


def main():
    print("Thinking...")
    information = """Amitabh Bachchan[a] (né Srivastava;[1] born 11 October 1942)[7] is an Indian actor who works in Hindi cinema. Widely considered one of the greatest, most accomplished and commercially successful actors in the history of Indian cinema,[8] he has starred in over 200 films. Bachchan has been called as the Shahenshah of Bollywood, Sadi ke Mahanayak (translated as superstar of the century in Hindi), Bollywood's Star of the Millennium, or simply Big B.[9] His dominance in the Indian film industry during the 1970s–80s led the French director François Truffaut to describe it as a "one-man industry".[10] He is a recipient of several accolades including seven National Film Awards and seventeen Filmfare Awards & one South Filmfare award.

Bachchan was born in Allahabad (now Prayagraj), and he was educated at Sherwood College, Nainital, Uttarakhand and Kirori Mal College, University of Delhi. His film career started in 1969 as a voice narrator in Mrinal Sen's film Bhuvan Shome, followed by work in early films such as Anand and Roti Kapada Aur Makaan. He achieved greater stardom in later years; beginning with Zanjeer, Deewaar, and Sholay that he embodied the "angry young man" in their Hindi films of the 1970s-1980s,[11][12] He consistently starred in the highest grossings of the year, includes Kabhi Kabhie, Hera Pheri, Amar Akbar Anthony, Don, Trishul, Muqaddar Ka Sikandar, Kaala Patthar, Dostana, Laawaris, Coolie and Mard.[13][14] Bachchan was voted the "greatest star of stage or screen" in the BBC Your Millennium online users poll in 1999.[15] In October 2003, Time magazine said he is the undisputed godfather of Bollywood.[16]

After taking a break from acting in the 1990s, his resurgence was marked in 2000 with Mohabbatein.[17] Since then he starred in several successful and acclaimed films like Baghban, Kabhi Khushi Kabhie Gham, Black, Kabhi Alvida Naa Kehna, Sarkar, Brahmāstra: Part One – Shiva, and Kalki 2898 AD.[18] For Agneepath, Black, Paa and Piku; he has won four National Film Award for Best Actor, making him the only actor to do so. Bachchan also made an appearance in a Hollywood film, The Great Gatsby (2013), in which he played a non-Indian Jewish character.[19]

Bachchan has won numerous accolades in his career, including record four National Film Awards in Best Actor category and many awards at international film festivals and award ceremonies. He has won sixteen Filmfare Awards and is the most nominated performer in any major acting category at Filmfare with 34 nominations in Best Actor and 42 nominations overall. The Government of India honoured him with the Padma Shri in 1984, the Padma Bhushan in 2001, the Padma Vibhushan in 2015, and India's highest award in the field of cinema, the Dadasaheb Phalke Award in 2018 for his contributions to the arts. The Government of France honoured him with its highest civilian honour, Officer of the Legion of Honour, in 2007 for his exceptional career in the world of cinema and beyond.

In addition to acting, Bachchan has worked as a playback singer, film producer, and television presenter. He has hosted several seasons of the game show Kaun Banega Crorepati, which is the Indian version of the game show franchise, Who Wants to Be a Millionaire?. He also entered politics for a time in the 1980s. Bachchan has also been involved in several humanitarian works and he is a brand endorser in India. Beyond the Indian subcontinent, he acquired a large overseas following of the South Asian diaspora, as well as others, in markets including Africa (South Africa, Eastern Africa, and Mauritius), the Middle East (especially Egypt and the UAE), the United Kingdom, Russia, Central Asia, the Caribbean (Guyana, Suriname, and Trinidad and Tobago), Oceania (Fiji, Australia, and New Zealand), Canada and the United States.[20]"""

    summary_template = """
given the information {information} about a persion I want to create:
1. A short summary of the person in 2-3 sentences.
2. A list of 2 key facts about the person."""

    summery_prompt = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )
    #llm = ChatOpenAI(model="gpt-4o", temperature=0)
    llm = ChatOllama(model="qwen3.5:9b", temperature=0)
    chain = summery_prompt | llm
    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()


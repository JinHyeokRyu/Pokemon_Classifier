import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image


st.title("Pokemon Classification Demo")
st.write("이미지를 업로드하면 어떤 포켓몬인지 맞춥니다!")

pokemon_classes = ['Abra', 'Aerodactyl', 'Alakazam', 'Alolan Sandslash', 'Arbok', 'Arcanine', 'Articuno',
                   'Beedrill', 'Bellsprout', 'Blastoise', 'Bulbasaur', 'Butterfree', 'Caterpie', 'Chansey',
                   'Charizard', 'Charmander', 'Charmeleon', 'Clefable', 'Clefairy', 'Cloyster', 'Cubone',
                   'Dewgong', 'Diglett', 'Ditto', 'Dodrio', 'Doduo', 'Dragonair', 'Dragonite', 'Dratini',
                   'Drowzee', 'Dugtrio', 'Eevee', 'Ekans', 'Electabuzz', 'Electrode', 'Exeggcute', 'Exeggutor',
                   'Farfetchd', 'Fearow', 'Flareon', 'Gastly', 'Gengar', 'Geodude', 'Gloom', 'Golbat', 'Goldeen',
                   'Golduck', 'Golem', 'Graveler', 'Grimer', 'Growlithe', 'Gyarados', 'Haunter', 'Hitmonchan',
                   'Hitmonlee', 'Horsea', 'Hypno', 'Ivysaur', 'Jigglypuff', 'Jolteon', 'Jynx', 'Kabuto', 'Kabutops',
                   'Kadabra', 'Kakuna', 'Kangaskhan', 'Kingler', 'Koffing', 'Krabby', 'Lapras', 'Lickitung',
                   'Machamp', 'Machoke', 'Machop', 'Magikarp', 'Magmar', 'Magnemite', 'Magneton', 'Mankey',
                   'Marowak', 'Meowth', 'Metapod', 'Mew', 'Mewtwo', 'Moltres', 'MrMime', 'Muk', 'Nidoking',
                   'Nidoqueen', 'Nidorina', 'Nidorino', 'Ninetales', 'Oddish', 'Omanyte', 'Omastar', 'Onix',
                   'Paras', 'Parasect', 'Persian', 'Pidgeot', 'Pidgeotto', 'Pidgey', 'Pikachu', 'Pinsir',
                   'Poliwag', 'Poliwhirl', 'Poliwrath', 'Ponyta', 'Porygon', 'Primeape', 'Psyduck', 'Raichu',
                   'Rapidash', 'Raticate', 'Rattata', 'Rhydon', 'Rhyhorn', 'Sandshrew', 'Sandslash', 'Scyther',
                   'Seadra', 'Seaking', 'Seel', 'Shellder', 'Slowbro', 'Slowpoke', 'Snorlax', 'Spearow', 'Squirtle',
                   'Starmie', 'Staryu', 'Tangela', 'Tauros', 'Tentacool','Tentacruel', 'Vaporeon', 'Venomoth',
                   'Venonat', 'Venusaur', 'Victreebel', 'Vileplume', 'Voltorb', 'Vulpix', 'Wartortle', 'Weedle',
                   'Weepinbell', 'Weezing', 'Wigglytuff', 'Zapdos', 'Zubat']


@st.cache_resource
def load_model():
    model = models.shufflenet_v2_x0_5() 
    model.fc = torch.nn.Linear(model.fc.in_features, 150)
    model.load_state_dict(torch.load("./models/shufflenet_KD.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

uploaded_file = st.file_uploader("포켓몬 이미지를 선택하세요...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 이미지 화면에 띄우기
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='업로드한 이미지', use_column_width=True)
    
    with st.spinner('포켓몬 도감 검색 중...'):

        input_img = test_transform(image).unsqueeze(0)
        
        with torch.no_grad():
            output = model(input_img)
            
        probabilities = F.softmax(output[0], dim=0)
        
        max_prob, top_idx = torch.max(probabilities, dim=0)
        
        confidence = max_prob.item() * 100
        predicted_name = pokemon_classes[top_idx.item()]
        
    st.success(f"결과: 이 포켓몬은 **{predicted_name}**일 확률이 **{confidence:.2f}%** 입니다!")
    st.progress(max_prob.item())
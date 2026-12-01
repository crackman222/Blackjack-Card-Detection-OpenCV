import cv2 as cv
import numpy as np
import pygame
import random
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

model = load_model('models/card_classifier_new.h5')

pygame.init()
WIDTH, HEIGHT = 800, 800
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Blackjack")
font = pygame.font.Font(None, 36)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (29, 117, 59)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
GRAY = (200, 200, 200)



CARD_WIDTH, CARD_HEIGHT = 100, 150
clock = pygame.time.Clock()

menu_active = True
selected_game = None

card_labels = ['AC', 'AD', 'AH', 'AS', '8C', '8D', '8H', '8S', '5C', '5D', '5H', '5S',
               '4C', '4D', '4H', '4S', 'JC', 'JD', 'JH', 'JS', 'JOKER', 'KC', 'KD', 'KH', 'KS',
               '9C', '9D', '9H', '9S', 'QC', 'QD', 'QH', 'QS', '7C', '7D', '7H', '7S',
               '6C', '6D', '6H', '6S', '10C', '10D', '10H', '10S', '3C', '3D', '3H', '3S',
               '2C', '2D', '2H', '2S']

card_values = {'2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, '10': 10,
               'J': 10, 'Q': 10, 'K': 10, 'A': 11, 'JOKER': 0}

SUITS = ['H', 'D', 'C', 'S']
RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']

cam = cv.VideoCapture(0,cv.CAP_DSHOW)
if not cam.isOpened():
    print("Error opening camera")
    exit()

lower = np.array([60 - 20, 100, 50])
upper = np.array([60 + 20, 255, 255])
kernel = np.ones((7, 7), np.uint8)

deck = [{'suit': suit, 'rank': rank, 'value': card_values[rank]} for suit in SUITS for rank in RANKS]
# random.shuffle(deck)

player_hand = []
dealer_hand = [deck.pop(), deck.pop()]
player_stand_state = False
game_over = False
result = ""
detected_card = None

player_balance = 1000  
current_bet = 0  
bet_input_active = True  
input_box = pygame.Rect(WIDTH // 2 - 100, HEIGHT // 2 + 100, 140, 40)  

pygame.key.start_text_input()

def detect_cards(image, previous_cards=None,model=model):
    height, width, _ = image.shape
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)
    maskinv = cv.bitwise_not(mask)

    # Clean mask
    mask = cv.erode(mask, kernel, iterations=8)
    mask = cv.dilate(mask, kernel, iterations=8)

    contours, _ = cv.findContours(maskinv, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    

    current_cards = []
    for contour in contours:
        x, y, w, h = cv.boundingRect(contour)
        
        if (x < width * 0.05 or x + w > width * 0.9 or 
            y < height * 0.1 or y + h > height * 0.9):
            continue
        if cv.contourArea(contour) > 1000: 
            epsilon = 0.02 * cv.arcLength(contour, True)
            approx = cv.approxPolyDP(contour, epsilon, True)

            if len(approx) == 4:
                x, y, w, h = cv.boundingRect(approx)
                aspect_ratio = w / float(h)
            
             # 0.65 to 0.75
                if aspect_ratio < 0.5 or aspect_ratio > 0.9:
                    continue

                pts = approx.reshape(4, 2)
                rect = np.zeros((4, 2), dtype="float32")

                s = pts.sum(axis=1)
                rect[0] = pts[np.argmin(s)]
                rect[2] = pts[np.argmax(s)]
                diff = np.diff(pts, axis=1)
                rect[1] = pts[np.argmin(diff)]
                rect[3] = pts[np.argmax(diff)]

                (tl, tr, br, bl) = rect
                rect = np.array([tl, tr, br, bl], dtype="float32")

                widthA = np.linalg.norm(br - bl)
                widthB = np.linalg.norm(tr - tl)
                maxWidth = max(int(widthA), int(widthB))

                heightA = np.linalg.norm(tr - br)
                heightB = np.linalg.norm(tl - bl)
                maxHeight = max(int(heightA), int(heightB))

                dst = np.array([
                    [0, 0],  
                    [maxWidth - 1, 0],  
                    [maxWidth - 1, maxHeight - 1],  
                    [0, maxHeight - 1]  
                ], dtype="float32")

                M = cv.getPerspectiveTransform(rect, dst)
                warped = cv.warpPerspective(image, M, (maxWidth, maxHeight))

                if maxWidth > maxHeight:
                    warped = cv.rotate(warped, cv.ROTATE_90_COUNTERCLOCKWISE)

                warped_resized = cv.resize(warped, (224, 224))
                card_array = img_to_array(warped_resized)
                card_array = np.expand_dims(card_array, axis=0)
                card_array = card_array / 255.0

                # Predict card
                prediction = model.predict(card_array)
                predicted_class_index = np.argmax(prediction, axis=1)[0]
                predicted_class = card_labels[predicted_class_index]

                current_cards.append(predicted_class)

                # Visualize detection
                cv.putText(image, f'{predicted_class}', (int(tl[0]), int(tl[1]) - 10), 
                           cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv.LINE_AA)

    added_cards = []
    removed_cards = []
    if previous_cards is not None:
        added_cards = [card for card in current_cards if card not in previous_cards]
        removed_cards = [card for card in previous_cards if card not in current_cards]

    return current_cards, added_cards, removed_cards, image

def load_image():
    global SUITS, RANKS
    images = {}
    folder = 'data/card_images/'
    for suit in SUITS:
        for rank in RANKS:
            name = f"{rank}{suit}.png"
            image = pygame.image.load(os.path.join(folder,name))
            images[f"{rank}{suit}"] = pygame.transform.scale(image, (CARD_WIDTH,CARD_HEIGHT))
    return images

card_images = load_image()

def calculate_score(hand):
    score = sum(card['value'] for card in hand)
    aces = sum(1 for card in hand if card['rank'] == 'A')
    while score > 21 and aces:
        score -= 10
        aces -= 1
    return score


def button(x, y, width, height, text, color, hover_color, action=None):
    mouse_pos = pygame.mouse.get_pos()
    click = pygame.mouse.get_pressed()

    if x + width > mouse_pos[0] > x and y + height > mouse_pos[1] > y:
        pygame.draw.rect(screen, hover_color, (x, y, width, height))
        if click[0] == 1 and action:
            action()
    else:
        pygame.draw.rect(screen, color, (x, y, width, height))

    button_text = font.render(text, True, WHITE)
    screen.blit(button_text, (x + (width // 2 - button_text.get_width() // 2), y + (height // 2 - button_text.get_height() // 2)))


def player_hit():
    global detected_cards, player_hand, game_over, current_bet
    for card in detected_cards:
        rank = card[:-1]  
        suit = card[-1]   
        value = card_values.get(rank, 0)

        new_card = {'rank': rank, 'suit': suit, 'value': value}

        if new_card not in player_hand:
            player_hand.append(new_card)

    if calculate_score(player_hand) > 21:
        game_over = True


def player_stand():
    global player_stand_state, game_over, result, player_balance
    global saved_player_hand
    player_stand_state = True

    saved_player_hand = player_hand.copy()

    if player_hand and not game_over:
        while calculate_score(dealer_hand) < 17:
            dealer_hand.append(deck.pop())
            pygame.time.wait(1000)
        dealer_score = calculate_score(dealer_hand)
        player_score = calculate_score(player_hand)
        if dealer_score > 21 or player_score > dealer_score:
            player_balance += current_bet
            result = "You win!"
        elif dealer_score > player_score:
            player_balance -= current_bet
            result = "Dealer wins."
        else:
            tie_breaker(player_score, dealer_score)
            return
        game_over = True

def restart_game():
    global deck, player_hand, dealer_hand, player_stand_state, game_over, result, detected_cards, current_bet, bet_input_active
    random.shuffle(deck)
    dealer_hand = [deck.pop(),deck.pop()]
    player_hand.clear()
    detected_cards.clear()
    bet_input_active = True
    player_stand_state = False
    game_over = False
    result = ""
    current_bet = 0

def roll_die():
    return random.randint(1, 6)

def player_die_roll():
    global screen, font
    player_roll = roll_die()
    dealer_roll = roll_die()

    player_roll_text = font.render(f"Player Roll: {player_roll}", True, WHITE)
    dealer_roll_text = font.render(f"Dealer Roll: {dealer_roll}", True, WHITE)
    screen.blit(player_roll_text, (WIDTH // 2 - player_roll_text.get_width() // 2, HEIGHT // 2 +50))
    screen.blit(dealer_roll_text, (WIDTH // 2 - dealer_roll_text.get_width() // 2, HEIGHT // 2 -50))

    pygame.display.flip()  
    pygame.time.wait(1000)
    return player_roll, dealer_roll

def handle_die_roll(player_balance, dealer_hand, player_hand, current_bet):
    player_roll, dealer_roll = player_die_roll()
    print(f"Player rolled: {player_roll}, Dealer rolled: {dealer_roll}")

    result = ""
    if player_roll > dealer_roll:
        # Player wins the die roll
        if dealer_hand:
            removed_card = dealer_hand.pop()
            print(f"Player removed card: {removed_card['rank']} of {removed_card['suit']}")
            result = "Player removed a card from the dealer's hand!"

            # Recalculate scores and determine the outcome
            dealer_score = calculate_score(dealer_hand)
            player_score = calculate_score(player_hand)

            if dealer_score > 21 or player_score > dealer_score:
                result += " You win!"
                player_balance += current_bet
            elif dealer_score == player_score:
                result += " It's a tie!"
            else:
                result += " Dealer still wins."
        else:
            result = "Dealer has no more cards! You win!"
            player_balance += 2* current_bet
    else:
        # Dealer wins the die roll
        result = "You lost the die roll! You lose double your bet."
        player_balance -= current_bet

    print(result)
    return player_balance, result, player_roll, dealer_roll

def tie_breaker(player_score, dealer_score):
    global result, player_balance, current_bet, game_over

    player_card_count = len(player_hand)
    dealer_card_count = len(dealer_hand)

    # Fewer cards win
    if player_card_count < dealer_card_count:
        player_balance += current_bet * 2
        result = "Tie broken: You win by fewer cards!"
        game_over = True
        return
    elif dealer_card_count < player_card_count:
        player_balance -= current_bet
        result = "Tie broken: Dealer wins by fewer cards."
        game_over = True
        return

    # Add 5 points for each rank > 10 (J, Q, K, A)
    player_bonus_score = player_score + sum(5 for card in player_hand if card['rank'] in ['J', 'Q', 'K', 'A'])
    dealer_bonus_score = dealer_score + sum(5 for card in dealer_hand if card['rank'] in ['J', 'Q', 'K', 'A'])

    if player_bonus_score > dealer_bonus_score:
        player_balance += current_bet * 2
        result = "Tie broken: You win by higher bonus score!"
        game_over = True
        return
    elif dealer_bonus_score > player_bonus_score:
        player_balance -= current_bet
        result = "Tie broken: Dealer wins by higher bonus score."
        game_over = True
        return

    # Compare suits 
    suit_rank = {'S': 4, 'H': 3, 'C': 2, 'D': 1}  # Spades > Hearts > Clubs > Diamonds
    player_best_card = max(player_hand, key=lambda card: (card_values[card['rank']], suit_rank[card['suit']]))
    dealer_best_card = max(dealer_hand, key=lambda card: (card_values[card['rank']], suit_rank[card['suit']]))

    if (card_values[player_best_card['rank']], suit_rank[player_best_card['suit']]) > \
       (card_values[dealer_best_card['rank']], suit_rank[dealer_best_card['suit']]):
        player_balance += current_bet * 2
        result = f"Tie broken: You win by {player_best_card['rank']} of {player_best_card['suit']}!"
    else:
        player_balance -= current_bet
        result = f"Tie broken: Dealer wins by  {dealer_best_card['rank']} of {dealer_best_card['suit']}."

    game_over = True

def main_menu():
  
    global menu_active, selected_game
    while menu_active:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:  # Press '1' for Blackjack
                    selected_game = "Blackjack"
                    menu_active = False
                elif event.key == pygame.K_2:  # Press '2' for another game
                    selected_game = "BlackJack+"
                    menu_active = False

        screen.fill(GREEN)
        

        button(WIDTH // 2 - 150, 300, 300, 80, "Blackjack", BLUE, GRAY, lambda: select_game("Blackjack"))
        button(WIDTH // 2 - 150, 400, 300, 80, "BlackJack+", BLUE, GRAY, lambda: select_game("BlackJack+"))

        pygame.display.flip()
        clock.tick(30)

def select_game(game_name):
    global menu_active, selected_game
    selected_game = game_name
    menu_active = False

def blackjack(): 
    global cam, deck, player_balance, player_hand, detected_cards
    global deck, dealer_hand, player_stand_state, game_over, result, bet_input_active, current_bet
    
    current_bet = 0  
    # bet_input_active = True  
    input_box = pygame.Rect(WIDTH // 2 - 100, HEIGHT // 2 + 100, 140, 40) 
    detected_cards = []
    def draw_card(x, y, card):
    # global card_images
    # pygame.draw.rect(screen, WHITE, (x, y, CARD_WIDTH, CARD_HEIGHT))
    # text = font.render(f"{card['rank']} {card['suit']}", True, BLACK)
    # screen.blit(text, (x + 5, y + CARD_HEIGHT // 2 - 10))
        card_name = f"{card['rank']}{card['suit']}"
        card_image = card_images.get(card_name)
        if card_image:
            screen.blit(card_image, (x, y))
        else:
            pygame.draw.rect(screen, WHITE, (x, y, CARD_WIDTH, CARD_HEIGHT))
            text = font.render(f"{card['rank']} {card['suit']}", True, BLACK)
            screen.blit(text, (x + 5, y + CARD_HEIGHT // 2 - 10))
    

    
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                cam.release()
                pygame.quit()
                exit()
            if bet_input_active:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN:  
                        if current_bet > 0 and current_bet <= player_balance:
                            bet_input_active = False
                            print("Bet placed:", current_bet)
                        else:
                            print("Invalid bet amount")
                    elif event.key == pygame.K_BACKSPACE:  
                        current_bet //= 10
                elif event.type == pygame.TEXTINPUT:  
                    if event.text.isdigit():  
                        current_bet = current_bet * 10 + int(event.text)
        
            elif not bet_input_active:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_h:  
                        player_hand.append(new_card)
                    elif event.key == pygame.K_s:  
                        player_stand()
        if bet_input_active:
            pygame.key.start_text_input()
        else:
            pygame.key.stop_text_input()

        screen.fill(GREEN)

        # Draw betting input UI only if betting is active
        if bet_input_active:
            # pygame.key.start_text_input()
            pygame.draw.rect(screen, WHITE, input_box, 2)
            bet_surface = font.render(f"${current_bet}", True, WHITE)
            screen.blit(bet_surface, (input_box.x + 5, input_box.y + 5))
            bet_text = font.render(f"Enter Bet: ", True, WHITE)
            screen.blit(bet_text, (WIDTH // 2 - 100, HEIGHT // 2 - 50))
        else:
            ret, frame = cam.read()
            if not ret:
                break
            # detected_card = detect_cards(frame)
            
            current_cards, added_cards, removed_cards, image = detect_cards(frame, detected_cards)

            rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
            ingame_frame = pygame.surfarray.make_surface(rgb)
            ingame_frame = pygame.transform.rotate(ingame_frame,-90)
            ingame_frame = pygame.transform.flip(ingame_frame,True,False)
            ingame_frame = pygame.transform.scale(ingame_frame,(400,300))

            for card in added_cards:
                rank = card[:-1]
                suit = card[-1]
                value = card_values.get(rank, 0)
                new_card = {'rank': rank, 'suit': suit, 'value': value}

                if new_card not in player_hand and calculate_score(player_hand) < 21:
                    player_hand.append(new_card)

                    if calculate_score(player_hand) > 21:
                        game_over = True
                        result = "Bust! Dealer wins."
                        player_balance -= current_bet
            
            # Remove cards that are no longer detected
            player_hand = [card for card in player_hand 
                           if f"{card['rank']}{card['suit']}" not in removed_cards]

            detected_cards = current_cards

            screen.blit(ingame_frame,(0,HEIGHT/2 - 150))   


        for i, card in enumerate(player_hand):
            draw_card(50 + i * (CARD_WIDTH + 10), HEIGHT - CARD_HEIGHT - 50, card)

        for i, card in enumerate(dealer_hand):
            if i == 0 and not player_stand_state:
                pygame.draw.rect(screen, BLACK, (50 + i * (CARD_WIDTH + 10), 50, CARD_WIDTH, CARD_HEIGHT))
            else:
                draw_card(50 + i * (CARD_WIDTH + 10), 50, card)

        if not bet_input_active:
            button(WIDTH - 200, HEIGHT - 150, 150, 50, "Hit", BLUE, GRAY, player_hit)
            button(WIDTH - 200, HEIGHT - 80, 150, 50, "Stand", RED, GRAY, player_stand)

        # player and dealer value
        player_score = calculate_score(player_hand)
        dealer_score = calculate_score(dealer_hand) if player_stand_state else 0
        player_text = font.render(f"Player Score: {player_score}", True, WHITE)
        dealer_text = font.render(f"Dealer Score: {dealer_score}", True, WHITE)

        # balance and bet
        balance_text = font.render(f"Balance: ${player_balance}", True, WHITE)
        screen.blit(balance_text, (WIDTH - balance_text.get_width() - 10, 10))

        bet_text = font.render(f"Bet: ${current_bet}", True, WHITE)
        screen.blit(bet_text, (WIDTH - bet_text.get_width() - 10, 50))

        screen.blit(player_text, (10, HEIGHT - 250))
        screen.blit(dealer_text, (10, 10))

        if game_over:
            result_text = font.render(result, True, WHITE)
            screen.blit(result_text, (WIDTH // 2 - result_text.get_width() // 2, HEIGHT // 2 - 150))
            button(WIDTH - 200, HEIGHT - 220, 150, 50, "Restart", BLACK, GRAY, restart_game)


        pygame.display.flip()
        clock.tick(30)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break


def blackjackplus():
    global cam, deck, player_balance, player_hand, detected_cards
    global deck, dealer_hand, player_stand_state, game_over, result, bet_input_active, current_bet
    
    current_bet = 0  
    # bet_input_active = True  
    input_box = pygame.Rect(WIDTH // 2 - 100, HEIGHT // 2 + 100, 140, 40) 
    detected_cards = []

    def draw_card(x, y, card):
        card_name = f"{card['rank']}{card['suit']}"
        card_image = card_images.get(card_name)
        if card_image:
            screen.blit(card_image, (x, y))
        else:
            pygame.draw.rect(screen, WHITE, (x, y, CARD_WIDTH, CARD_HEIGHT))
            text = font.render(f"{card['rank']} {card['suit']}", True, BLACK)
            screen.blit(text, (x + 5, y + CARD_HEIGHT // 2 - 10))
    
    def roll_die_button_action():
        global player_balance, result, player_roll, dealer_roll
        player_balance, result, player_roll, dealer_roll = handle_die_roll(player_balance, dealer_hand, player_hand, current_bet)
      
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                cam.release()
                pygame.quit()
                exit()
            if bet_input_active:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN:  
                        if current_bet > 0 and current_bet <= player_balance:
                            bet_input_active = False
                            print("Bet placed:", current_bet)
                        else:
                            print("Invalid bet amount")
                    elif event.key == pygame.K_BACKSPACE:  
                        current_bet //= 10
                elif event.type == pygame.TEXTINPUT:  
                    if event.text.isdigit():  
                        current_bet = current_bet * 10 + int(event.text)
        
            elif not bet_input_active:
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_h:  
                        player_hit()
                    elif event.key == pygame.K_s:  
                        player_stand()
        if bet_input_active:
            pygame.key.start_text_input()
        else:
            pygame.key.stop_text_input()

        screen.fill(GREEN)

        if bet_input_active:
            pygame.draw.rect(screen, WHITE, input_box, 2)
            bet_surface = font.render(f"${current_bet}", True, WHITE)
            screen.blit(bet_surface, (input_box.x + 5, input_box.y + 5))
            bet_text = font.render(f"Enter Bet: ", True, WHITE)
            screen.blit(bet_text, (WIDTH // 2 - 100, HEIGHT // 2 - 50))
        elif not bet_input_active:
            ret, frame = cam.read()
            if not ret:
                break
            
            if not player_stand_state:
                current_cards, added_cards, removed_cards, image = detect_cards(frame, detected_cards)

            rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)

            if not game_over:
                ingame_frame = pygame.surfarray.make_surface(rgb)
                ingame_frame = pygame.transform.rotate(ingame_frame,-90)
                ingame_frame = pygame.transform.flip(ingame_frame,True,False)
                ingame_frame = pygame.transform.scale(ingame_frame,(400,300))

            if not player_stand_state:
                current_cards, added_cards, removed_cards, image = detect_cards(frame, detected_cards)
    
                for card in added_cards:
                    rank = card[:-1]
                    suit = card[-1]
                    value = card_values.get(rank, 0)
                    new_card = {'rank': rank, 'suit': suit, 'value': value}

                    if new_card not in player_hand and calculate_score(player_hand) < 21:
                        player_hand.append(new_card)

                        if calculate_score(player_hand) > 21:
                            game_over = True
                            result = "Bust! Dealer wins."
                            player_balance -= current_bet
                
                # Remove cards that are no longer detected
                player_hand = [card for card in player_hand 
                            if f"{card['rank']}{card['suit']}" not in removed_cards]

            detected_cards = current_cards

            screen.blit(ingame_frame,(0,HEIGHT/2 - 150))   


        for i, card in enumerate(player_hand):
            draw_card(50 + i * (CARD_WIDTH + 10), HEIGHT - CARD_HEIGHT - 50, card)

        for i, card in enumerate(dealer_hand):
            if i == 0 and not player_stand_state:
                pygame.draw.rect(screen, BLACK, (50 + i * (CARD_WIDTH + 10), 50, CARD_WIDTH, CARD_HEIGHT))
            else:
                draw_card(50 + i * (CARD_WIDTH + 10), 50, card)

        if not bet_input_active:
            button(WIDTH - 200, HEIGHT - 80, 150, 50, "Stand", RED, GRAY, player_stand)

        # player and dealer value
        player_score = calculate_score(player_hand)
        dealer_score = calculate_score(dealer_hand) if player_stand_state else 0
        player_text = font.render(f"Player Score: {player_score}", True, WHITE)
        dealer_text = font.render(f"Dealer Score: {dealer_score}", True, WHITE)

        # balance and bet
        balance_text = font.render(f"Balance: ${player_balance}", True, WHITE)
        screen.blit(balance_text, (WIDTH - balance_text.get_width() - 10, 10))

        bet_text = font.render(f"Bet: ${current_bet}", True, WHITE)
        screen.blit(bet_text, (WIDTH - bet_text.get_width() - 10, 50))

        screen.blit(player_text, (10, HEIGHT - 250))
        screen.blit(dealer_text, (10, 10))

        if game_over:
            result_text = font.render(result, True, WHITE)
            screen.blit(result_text, (WIDTH // 2 - result_text.get_width() // 2, HEIGHT // 2 - 150))
            button(WIDTH - 200, HEIGHT - 220, 150, 50, "Restart", BLACK, GRAY, restart_game)

            if "Dealer wins" in result:
                # roll_die_button = lambda: roll_die_button_action()
                button(WIDTH - 200, HEIGHT - 290, 150, 50, "Roll Die", BLACK, GRAY, roll_die_button_action)


        pygame.display.flip()
        clock.tick(30)
    

while True:
    if menu_active:
        main_menu()
    else:
        if selected_game == "Blackjack":
            blackjack()
        elif selected_game == "BlackJack+":
            blackjackplus()

cam.release()
cv.destroyAllWindows()
pygame.quit()

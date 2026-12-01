import cv2 as cv
import numpy as np
import pygame
import random
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

model = load_model('models/card_classifier_new.h5')

pygame.init()
WIDTH, HEIGHT = 1000, 1000
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Blackjack")
font = pygame.font.Font(None, 36)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (34, 139, 34)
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

cam = cv.VideoCapture(0,)
if not cam.isOpened():
    print("Error opening camera")
    exit()

lower = np.array([60 - 20, 100, 50])
upper = np.array([60 + 20, 255, 255])
kernel = np.ones((7, 7), np.uint8)

deck = [{'suit': suit, 'rank': rank, 'value': card_values[rank]} for suit in SUITS for rank in RANKS]
random.shuffle(deck)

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

def detect_card(image):
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)
    maskinv = cv.bitwise_not(mask)

    # Clean mask
    mask = cv.erode(mask, kernel, iterations=8)
    mask = cv.dilate(mask, kernel, iterations=8)

    contours, _ = cv.findContours(maskinv, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        largest_contour = max(contours, key=cv.contourArea)
        epsilon = 0.02 * cv.arcLength(largest_contour, True)
        approx = cv.approxPolyDP(largest_contour, epsilon, True)

        if len(approx) == 4:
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

            warped_resized = cv.resize(warped, (224, 224))
            card_array = img_to_array(warped_resized)
            card_array = np.expand_dims(card_array, axis=0)
            card_array = card_array / 255.0

            prediction = model.predict(card_array)
            predicted_class_index = np.argmax(prediction, axis=1)[0]
            predicted_class = card_labels[predicted_class_index]

            cv.putText(image, f'{predicted_class}', (int(tl[0]), int(tl[1]) - 10), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv.LINE_AA)

            return card_labels[predicted_class_index]

    return None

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


# def draw_card(x, y, card):
#     # global card_images
#     # pygame.draw.rect(screen, WHITE, (x, y, CARD_WIDTH, CARD_HEIGHT))
#     # text = font.render(f"{card['rank']} {card['suit']}", True, BLACK)
#     # screen.blit(text, (x + 5, y + CARD_HEIGHT // 2 - 10))
#     card_name = f"{card['rank']}{card['suit']}"
#     card_image = card_images.get(card_name)
#     if card_image:
#         screen.blit(card_image, (x, y))
#     else:
#         pygame.draw.rect(screen, WHITE, (x, y, CARD_WIDTH, CARD_HEIGHT))
#         text = font.render(f"{card['rank']} {card['suit']}", True, BLACK)
#         screen.blit(text, (x + 5, y + CARD_HEIGHT // 2 - 10))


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
    global detected_card, game_over
    if detected_card:
        rank = detected_card[:-1]
        value = card_values.get(rank, 0)
        player_hand.append({'rank': rank, 'suit': detected_card[-1], 'value': value})
        detected_card = None
        if calculate_score(player_hand) > 21:
            game_over = True


def player_stand():
    global player_stand_state, game_over, result, player_balance
    player_stand_state = True
    while calculate_score(dealer_hand) < 17:
        dealer_hand.append(deck.pop())
    dealer_score = calculate_score(dealer_hand)
    player_score = calculate_score(player_hand)
    if dealer_score > 21 or player_score > dealer_score:
        player_balance += current_bet
        result = "You win!"
    elif dealer_score > player_score:
        player_balance -= current_bet
        result = "Dealer wins."
    else:
        pass
        result = "It's a tie!"
    game_over = True

def restart_game():
    global deck, player_hand, dealer_hand, player_stand_state, game_over, result, detected_card, current_bet, bet_input_active
    random.shuffle(deck)
    dealer_hand = [deck.pop(),deck.pop()]
    player_hand.clear()
    bet_input_active = True
    player_stand_state = False
    game_over = False
    result = ""
    current_bet = 0
    # detect_card = None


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
                    selected_game = "OtherGame"
                    menu_active = False

        # Draw menu screen
        screen.fill(BLACK)
        title_text = font.render("Choose Your Game", True, WHITE)
        screen.blit(title_text, (WIDTH // 2 - title_text.get_width() // 2, 100))

        # Game selection buttons
        button(WIDTH // 2 - 150, 300, 300, 80, "1. Blackjack", BLUE, GRAY, lambda: select_game("Blackjack"))
        button(WIDTH // 2 - 150, 400, 300, 80, "2. Other Game", GREEN, GRAY, lambda: select_game("OtherGame"))

        pygame.display.flip()
        clock.tick(30)

def select_game(game_name):
    global menu_active, selected_game
    selected_game = game_name
    menu_active = False

def blackjack(): 
    global cam, deck, player_balance
    global deck, player_hand, dealer_hand, player_stand_state, game_over, result, detected_card, current_bet, bet_input_active
    # player_hand = []
    # dealer_hand = [deck.pop(), deck.pop()]
    # player_stand_state = False
    # game_over = False
    # result = ""
    # detected_card = None

    # player_balance = 1000  
    current_bet = 0  
    # bet_input_active = True  
    input_box = pygame.Rect(WIDTH // 2 - 100, HEIGHT // 2 + 100, 140, 40) 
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
                        player_hit()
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
            detected_card = detect_card(frame)

            # ingame camera ui
            ingame_frame = pygame.surfarray.make_surface(frame)
            ingame_frame = pygame.transform.rotate(ingame_frame,-90)
            ingame_frame = pygame.transform.flip(ingame_frame,True,False)
            ingame_frame = pygame.transform.scale(ingame_frame,(400,300))

            screen.blit(ingame_frame,(0,HEIGHT/2 - 150))   
        
        
        # ret, frame = cam.read()
        # if not ret:
        #     break
        # detected_card = detect_card(frame)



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
            screen.blit(result_text, (WIDTH // 2 - result_text.get_width() // 2, HEIGHT // 2))
            button(WIDTH - 200, HEIGHT - 220, 150, 50, "Restart", BLACK, GRAY, restart_game)


        pygame.display.flip()
        clock.tick(30)

        # cv.imshow('Card Detection', frame)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break


def other_game():
    """Placeholder for another game."""
    print("Other game started!")
    global cam, card_images
    # Initialize game variables
    player_hand = [deck.pop() for _ in range(5)]
    bot_hand = [deck.pop() for _ in range(5)]
    draw_pile = deck
    discard_pile = [draw_pile.pop()]
    current_suit = discard_pile[-1]['suit']
    current_rank = discard_pile[-1]['rank']
    game_over = False
    player_turn = True
    result = ""

    def draw_card(x, y, card):
   
        card_name = f"{card['rank']}{card['suit']}"
        card_image = card_images.get(card_name)

        if card_image:
            screen.blit(card_image, (x, y))
            font = pygame.font.SysFont('Arial', 20)  
            card_text = f"{card['rank']} of {card['suit']}"
            text_surface = font.render(card_text, True, WHITE)
            screen.blit(text_surface, (x + CARD_WIDTH // 2 - text_surface.get_width() // 2, y - 25))
        else:
            raise ValueError(f"Card image for {card_name} not found!")

    def can_play_card(card):
        return card['suit'] == current_suit or card['rank'] == current_rank or card['rank'] == '8'

    def bot_play():
        for card in bot_hand:
            if can_play_card(card):
                bot_hand.remove(card)
                discard_pile.append(card)
                return card
        draw_card(bot_hand)
        return None

    while not game_over:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                cam.release()
                pygame.quit()
                exit()

        screen.fill(GREEN)

        # Display current discard pile
        if discard_pile:
            draw_card(WIDTH // 2 - CARD_WIDTH // 2, HEIGHT // 2 - CARD_HEIGHT // 2, discard_pile[-1])

        # Draw player hand
        for i, card in enumerate(player_hand):
            draw_card(50 + i * (CARD_WIDTH + 10), HEIGHT - CARD_HEIGHT - 50, card)

        for i, card in enumerate(bot_hand):
            draw_card(50 + i * (CARD_WIDTH + 10), 50, card)

        # Player's Turn
        if player_turn:
            for i, card in enumerate(player_hand):
                if pygame.mouse.get_pressed()[0]:  # Left click
                    mouse_pos = pygame.mouse.get_pos()
                    if (
                        50 + i * (CARD_WIDTH + 10) < mouse_pos[0] < 50 + (i + 1) * (CARD_WIDTH + 10)
                        and HEIGHT - CARD_HEIGHT - 50 < mouse_pos[1] < HEIGHT - 50
                    ):
                        if can_play_card(card):
                            player_hand.pop(i)
                            discard_pile.append(card)
                            current_suit = card['suit']  # Handle 8 logic
                            current_rank = card['rank']
                            player_turn = False
                            break
                        else:
                            print("Invalid move!")

            # Draw a card if no valid card is played
            if not player_turn and all(not can_play_card(card) for card in player_hand):
                draw_card(player_hand)
                player_turn = False

        else:  # Bot's Turn
            bot_card = bot_play()
            if bot_card:
                current_suit = bot_card['suit'] if bot_card['rank'] != '8' else random.choice(SUITS)
                current_rank = bot_card['rank']
            player_turn = True

        # Check game end conditions
        if not player_hand:
            game_over = True
            result = "You win!"
        elif not bot_hand:
            game_over = True
            result = "Bot wins!"

        # Display result if the game is over
        if game_over:
            result_text = font.render(result, True, WHITE)
            screen.blit(result_text, (WIDTH // 2 - result_text.get_width() // 2, HEIGHT // 2))
            button(WIDTH // 2 - 75, HEIGHT // 2 + 50, 150, 50, "Restart", BLACK, GRAY, restart_game)

        pygame.display.flip()
        clock.tick(30)
    pygame.time.wait(2000)
    global menu_active
    menu_active = True

while True:
    if menu_active:
        main_menu()
    else:
        if selected_game == "Blackjack":
            blackjack()
        elif selected_game == "OtherGame":
            other_game()

cam.release()
cv.destroyAllWindows()
pygame.quit()

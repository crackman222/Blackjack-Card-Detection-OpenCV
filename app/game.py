import pygame
import random

pygame.init()

WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Blackjack")

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (34, 139, 34)
RED = (255, 0, 0)
font = pygame.font.Font(None, 36)

CARD_WIDTH, CARD_HEIGHT = 100, 150

SUITS = ['H', 'D', 'C', 'S']
RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
VALUES = {str(i): i for i in range(2, 11)}
VALUES.update({'J': 10, 'Q': 10, 'K': 10, 'A': 11})


def create_deck():
    deck = [{'suit': suit, 'rank': rank, 'value': VALUES[rank]} for suit in SUITS for rank in RANKS]
    random.shuffle(deck)
    return deck


def calculate_score(hand):
    score = sum(card['value'] for card in hand)
    # Adjust for aces if score > 21
    aces = sum(1 for card in hand if card['rank'] == 'A')
    while score > 21 and aces:
        score -= 10
        aces -= 1
    return score


def draw_card(x, y, card):
    pygame.draw.rect(screen, WHITE, (x, y, CARD_WIDTH, CARD_HEIGHT))
    text = font.render(f"{card['rank']} {card['suit']}", True, BLACK)
    screen.blit(text, (x + 5, y + CARD_HEIGHT // 2 - 10))


def reset_game():
    global deck, player_hand, dealer_hand, player_stand, game_over, result
    deck = create_deck()
    player_hand = [deck.pop(), deck.pop()]
    dealer_hand = [deck.pop(), deck.pop()]
    player_stand = False
    game_over = False
    result = ""

deck = create_deck()
player_hand = [deck.pop(), deck.pop()]
dealer_hand = [deck.pop(), deck.pop()]
player_stand = False
game_over = False
result = ""

# Main loop
running = True
while running:
    screen.fill(GREEN)
    
    # Draw player and dealer hands
    for i, card in enumerate(player_hand):
        draw_card(50 + i * (CARD_WIDTH + 10), HEIGHT - CARD_HEIGHT - 50, card)
    for i, card in enumerate(dealer_hand):
        if i == 0 and not player_stand:  # Hide dealer's first card until player stands
            pygame.draw.rect(screen, BLACK, (50 + i * (CARD_WIDTH + 10), 50, CARD_WIDTH, CARD_HEIGHT))
        else:
            draw_card(50 + i * (CARD_WIDTH + 10), 50, card)
    
    # Display scores
    player_score = calculate_score(player_hand)
    dealer_score = calculate_score(dealer_hand) if player_stand else 0
    
    player_text = font.render(f"Player Score: {player_score}", True, WHITE)
    dealer_text = font.render(f"Dealer Score: {dealer_score}", True, WHITE)
    screen.blit(player_text, (10, HEIGHT - 30))
    screen.blit(dealer_text, (10, 10))
    
    if game_over:
        result_text = font.render(f"{result}", True, RED)
        screen.blit(result_text, (WIDTH // 2 - 100, HEIGHT // 2))
        restart_text = font.render("Press 'R' to Restart", True, WHITE)
        screen.blit(restart_text, (WIDTH // 2 - 120, HEIGHT // 2 + 50))
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if not game_over:
                if event.key == pygame.K_h:  # Hit
                    player_hand.append(deck.pop())
                    if calculate_score(player_hand) > 21:
                        result = "You busted! Dealer wins."
                        game_over = True
                elif event.key == pygame.K_s:  # Stand
                    player_stand = True
                    while calculate_score(dealer_hand) < 17:
                        dealer_hand.append(deck.pop())
                    dealer_score = calculate_score(dealer_hand)
                    if dealer_score > 21 or player_score > dealer_score:
                        result = "You win!"
                    elif dealer_score > player_score:
                        result = "Dealer wins."
                    else:
                        result = "It's a tie!"
                    game_over = True
            elif event.key == pygame.K_r:  
                reset_game()
    
    pygame.display.flip()

pygame.quit()

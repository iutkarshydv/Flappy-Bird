import pygame
import random
import numpy as np
import os

class FlappyBird:
    """
    Flappy Bird game environment
    Provides an interface for the DQN agent to interact with the game
    """
    # Game constants
    SCREEN_WIDTH = 288
    SCREEN_HEIGHT = 512
    PIPE_GAP = 100
    BIRD_WIDTH = 34
    BIRD_HEIGHT = 24
    PIPE_WIDTH = 52
    GROUND_HEIGHT = 112
    GRAVITY = 1
    FLAP_POWER = -10
    PIPE_SPEED = 4
    
    def __init__(self, render=True):
        self.render = render
        
        if render:
            pygame.init()
            self.screen = pygame.display.set_mode((self.SCREEN_WIDTH, self.SCREEN_HEIGHT))
            pygame.display.set_caption('Flappy Bird AI')
            self.clock = pygame.time.Clock()
            
            # Load images
            self.load_images()
            
            # Load sounds
            pygame.mixer.init()
            if os.path.exists('assets/point.wav'):
                self.point_sound = pygame.mixer.Sound('assets/point.wav')
                self.die_sound = pygame.mixer.Sound('assets/die.wav')
                self.wing_sound = pygame.mixer.Sound('assets/wing.wav')
        
        # Game state
        self.reset()
        
    def load_images(self):
        """Load game images or create simple shapes if images don't exist"""
        try:
            self.background_img = pygame.image.load('assets/background.png').convert()
            self.bird_imgs = [
                pygame.image.load('assets/bird1.png').convert_alpha(),
                pygame.image.load('assets/bird2.png').convert_alpha(),
                pygame.image.load('assets/bird3.png').convert_alpha()
            ]
            self.pipe_img = pygame.image.load('assets/pipe.png').convert_alpha()
            self.ground_img = pygame.image.load('assets/ground.png').convert_alpha()
        except:
            # If images don't exist, create simple colored rectangles
            print("Could not load images, using simple shapes instead")
            self.background_img = pygame.Surface((self.SCREEN_WIDTH, self.SCREEN_HEIGHT))
            self.background_img.fill((135, 206, 250))  # Sky blue
            
            self.bird_imgs = []
            bird_surface = pygame.Surface((self.BIRD_WIDTH, self.BIRD_HEIGHT), pygame.SRCALPHA)
            pygame.draw.ellipse(bird_surface, (255, 255, 0), (0, 0, self.BIRD_WIDTH, self.BIRD_HEIGHT))  # Yellow
            self.bird_imgs = [bird_surface for _ in range(3)]
            
            self.pipe_img = pygame.Surface((self.PIPE_WIDTH, self.SCREEN_HEIGHT), pygame.SRCALPHA)
            pygame.draw.rect(self.pipe_img, (0, 128, 0), (0, 0, self.PIPE_WIDTH, self.SCREEN_HEIGHT))  # Green
            
            self.ground_img = pygame.Surface((self.SCREEN_WIDTH, self.GROUND_HEIGHT))
            self.ground_img.fill((222, 184, 135))  # Tan
    
    def reset(self):
        """Reset the game state"""
        self.bird_x = 50
        self.bird_y = self.SCREEN_HEIGHT // 2
        self.bird_vel_y = 0
        self.bird_flap = False
        self.bird_frame = 0
        self.bird_angle = 0
        
        self.score = 0
        self.distance = 0
        self.game_over = False
        
        # Create initial pipes
        self.pipes = []
        self.add_pipe()
        
        # Ground position
        self.ground_x = 0
        
        # For reward calculation
        self.last_pipe_x = self.pipes[0][0]
        
        return self.get_state()
    
    def add_pipe(self):
        """Add a new pipe to the game"""
        pipe_x = self.SCREEN_WIDTH if not self.pipes else self.pipes[-1][0] + 200
        pipe_height = random.randint(80, 350)
        self.pipes.append([pipe_x, pipe_height])
    
    def get_state(self):
        """
        Get the current state of the game for the agent
        State includes:
        - Bird's y position (normalized)
        - Bird's velocity (normalized)
        - Distance to next pipe (normalized)
        - Height of next pipe opening (normalized)
        """
        # Find the next pipe
        next_pipe = None
        for pipe in self.pipes:
            if pipe[0] + self.PIPE_WIDTH > self.bird_x:
                next_pipe = pipe
                break
        
        if next_pipe is None:
            next_pipe = self.pipes[0]
        
        # Calculate state values
        bird_y_norm = self.bird_y / self.SCREEN_HEIGHT
        bird_vel_norm = (self.bird_vel_y + 15) / 30  # Normalize between -15 and 15
        pipe_dist_norm = (next_pipe[0] - self.bird_x) / self.SCREEN_WIDTH
        pipe_height_norm = next_pipe[1] / self.SCREEN_HEIGHT
        
        return np.array([bird_y_norm, bird_vel_norm, pipe_dist_norm, pipe_height_norm])
    
    def step(self, action):
        """
        Take a step in the game based on the action
        action: 0 = do nothing, 1 = flap
        Returns: next_state, reward, done, info
        """
        if self.game_over:
            return self.get_state(), 0, True, {"score": self.score}
        
        # Process action
        self.bird_flap = action == 1
        
        # Update bird position and velocity
        if self.bird_flap:
            self.bird_vel_y = self.FLAP_POWER
            if self.render and hasattr(self, 'wing_sound'):
                self.wing_sound.play()
        
        self.bird_vel_y += self.GRAVITY
        self.bird_y += self.bird_vel_y
        
        # Update bird angle based on velocity
        self.bird_angle = -self.bird_vel_y * 2
        
        # Update ground position
        self.ground_x = (self.ground_x - self.PIPE_SPEED) % 48
        
        # Update pipes and check for collisions
        reward = 0.1  # Small reward for staying alive
        pipe_removed = False
        
        for i, pipe in enumerate(self.pipes):
            # Move pipe
            pipe[0] -= self.PIPE_SPEED
            
            # Check if bird passed the pipe
            if not pipe_removed and pipe[0] + self.PIPE_WIDTH < self.bird_x:
                pipe_removed = True
                self.score += 1
                reward += 1.0  # Reward for passing a pipe
                if self.render and hasattr(self, 'point_sound'):
                    self.point_sound.play()
            
            # Check for collision with pipe
            if self.check_collision(pipe):
                self.game_over = True  # End episode on pipe collision
                reward = -1.0  # Penalty for collision
                if self.render and hasattr(self, 'die_sound'):
                    self.die_sound.play()
                break
        
        # Remove pipes that are off screen
        if self.pipes and self.pipes[0][0] < -self.PIPE_WIDTH:
            self.pipes.pop(0)
        
        # Add new pipe when needed
        if len(self.pipes) < 3:
            self.add_pipe()
        
        # Check for collision with ground or ceiling
        if self.bird_y >= self.SCREEN_HEIGHT - self.GROUND_HEIGHT - self.BIRD_HEIGHT or self.bird_y <= 0:
            self.game_over = True  # End episode on ground/ceiling collision
            reward = -1.0  # Penalty for collision
            if self.render and hasattr(self, 'die_sound'):
                self.die_sound.play()
        
        # Update distance traveled
        self.distance += self.PIPE_SPEED
        
        # Render if needed
        if self.render:
            self.render_game()
        
        return self.get_state(), reward, self.game_over, {"score": self.score}
    
    def check_collision(self, pipe):
        """Check if the bird collides with a pipe"""
        # Bird hitbox
        bird_rect = pygame.Rect(
            self.bird_x, 
            self.bird_y, 
            self.BIRD_WIDTH, 
            self.BIRD_HEIGHT
        )
        
        # Top pipe hitbox
        top_pipe_rect = pygame.Rect(
            pipe[0], 
            0, 
            self.PIPE_WIDTH, 
            pipe[1]
        )
        
        # Bottom pipe hitbox
        bottom_pipe_rect = pygame.Rect(
            pipe[0], 
            pipe[1] + self.PIPE_GAP, 
            self.PIPE_WIDTH, 
            self.SCREEN_HEIGHT
        )
        
        # Check for collision
        return bird_rect.colliderect(top_pipe_rect) or bird_rect.colliderect(bottom_pipe_rect)
    
    def render_game(self):
        """Render the game state"""
        # Draw background
        self.screen.blit(self.background_img, (0, 0))
        
        # Draw pipes
        for pipe in self.pipes:
            # Top pipe (flipped)
            top_pipe = pygame.transform.flip(self.pipe_img, False, True)
            self.screen.blit(top_pipe, (pipe[0], pipe[1] - self.SCREEN_HEIGHT))
            
            # Bottom pipe
            self.screen.blit(self.pipe_img, (pipe[0], pipe[1] + self.PIPE_GAP))
        
        # Draw ground
        self.screen.blit(self.ground_img, (self.ground_x, self.SCREEN_HEIGHT - self.GROUND_HEIGHT))
        self.screen.blit(self.ground_img, (self.ground_x + self.SCREEN_WIDTH, self.SCREEN_HEIGHT - self.GROUND_HEIGHT))
        
        # Draw bird
        bird_surface = self.bird_imgs[self.bird_frame // 5 % 3]
        rotated_bird = pygame.transform.rotate(bird_surface, self.bird_angle)
        self.screen.blit(rotated_bird, (self.bird_x, self.bird_y))
        
        # Draw score
        font = pygame.font.SysFont('Arial', 30)
        score_text = font.render(f'Score: {self.score}', True, (255, 255, 255))
        self.screen.blit(score_text, (10, 10))
        
        # Update display
        pygame.display.update()
        self.clock.tick(30)
        
        # Update bird animation frame
        self.bird_frame += 1
    
    def close(self):
        """Close the game"""
        if self.render:
            pygame.quit()

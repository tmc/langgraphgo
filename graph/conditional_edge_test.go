package graph

import (
	"context"
	"testing"

	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/schema"
)

func TestConditionalEdge(t *testing.T) {
	tests := []struct {
		name           string
		setupGraph     func() *MessageGraph
		input          []llms.MessageContent
		expectedOutput string
		expectError    bool
	}{
		{
			name: "simple conditional edge",
			setupGraph: func() *MessageGraph {
				g := NewMessageGraph()

				// Add a node that checks the input
				g.AddNode("checker", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					// Simple logic: if message contains "hello", go to hello_node, otherwise go to goodbye_node
					if len(state) > 0 {
						content := state[0].Parts[0].(llms.TextContent).Text
						if content == "hello" {
							return append(state, llms.TextParts(schema.ChatMessageTypeAI, "check: hello")), nil
						}
					}
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "check: other")), nil
				})

				g.AddNode("hello_node", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Hello there!")), nil
				})

				g.AddNode("goodbye_node", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "Goodbye!")), nil
				})

				// Add conditional edge from checker
				g.AddConditionalEdge("checker", func(ctx context.Context, state []llms.MessageContent) (string, error) {
					if len(state) > 1 {
						content := state[1].Parts[0].(llms.TextContent).Text
						if content == "check: hello" {
							return "hello_node", nil
						}
					}
					return "goodbye_node", nil
				}, nil)

				// Add edges from hello_node and goodbye_node to END
				g.AddEdge("hello_node", END)
				g.AddEdge("goodbye_node", END)

				g.SetEntryPoint("checker")
				return g
			},
			input:          []llms.MessageContent{llms.TextParts(schema.ChatMessageTypeHuman, "hello")},
			expectedOutput: "Hello there!",
			expectError:    false,
		},
		{
			name: "conditional edge with path map",
			setupGraph: func() *MessageGraph {
				g := NewMessageGraph()

				g.AddNode("decision", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					if len(state) > 0 {
						content := state[0].Parts[0].(llms.TextContent).Text
						if content == "A" {
							return append(state, llms.TextParts(schema.ChatMessageTypeAI, "option_A")), nil
						}
						return append(state, llms.TextParts(schema.ChatMessageTypeAI, "option_B")), nil
					}
					return state, nil
				})

				g.AddNode("path_a", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "You chose path A")), nil
				})

				g.AddNode("path_b", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "You chose path B")), nil
				})

				// Add conditional edge with path mapping
				g.AddConditionalEdge("decision", func(ctx context.Context, state []llms.MessageContent) (string, error) {
					if len(state) > 1 {
						content := state[1].Parts[0].(llms.TextContent).Text
						return content, nil // Returns "option_A" or "option_B"
					}
					return "option_B", nil
				}, map[string]string{
					"option_A": "path_a",
					"option_B": "path_b",
				})

				g.AddEdge("path_a", END)
				g.AddEdge("path_b", END)

				g.SetEntryPoint("decision")
				return g
			},
			input:          []llms.MessageContent{llms.TextParts(schema.ChatMessageTypeHuman, "A")},
			expectedOutput: "You chose path A",
			expectError:    false,
		},
		{
			name: "conditional edge returning END",
			setupGraph: func() *MessageGraph {
				g := NewMessageGraph()

				g.AddNode("start", func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error) {
					return append(state, llms.TextParts(schema.ChatMessageTypeAI, "start_processed")), nil
				})

				// Add conditional edge that can return END
				g.AddConditionalEdge("start", func(ctx context.Context, state []llms.MessageContent) (string, error) {
					return END, nil
				}, nil)

				g.SetEntryPoint("start")
				return g
			},
			input:          []llms.MessageContent{llms.TextParts(schema.ChatMessageTypeHuman, "test")},
			expectedOutput: "start_processed",
			expectError:    false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := tt.setupGraph()
			runnable, err := g.Compile()
			if err != nil {
				t.Fatalf("Failed to compile graph: %v", err)
			}

			result, err := runnable.Invoke(context.Background(), tt.input)
			if tt.expectError {
				if err == nil {
					t.Errorf("Expected error but got none")
				}
				return
			}

			if err != nil {
				t.Fatalf("Unexpected error: %v", err)
			}

			// Check if the expected output is in the result
			found := false
			for _, msg := range result {
				for _, part := range msg.Parts {
					if textPart, ok := part.(llms.TextContent); ok {
						if textPart.Text == tt.expectedOutput {
							found = true
							break
						}
					}
				}
				if found {
					break
				}
			}

			if !found {
				t.Errorf("Expected output '%s' not found in result", tt.expectedOutput)
			}
		})
	}
}

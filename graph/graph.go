package graph

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/tmc/langchaingo/llms"
)

// END is a special constant used to represent the end node in the graph.
const END = "END"

var (
	// ErrEntryPointNotSet is returned when the entry point of the graph is not set.
	ErrEntryPointNotSet = errors.New("entry point not set")

	// ErrNodeNotFound is returned when a node is not found in the graph.
	ErrNodeNotFound = errors.New("node not found")

	// ErrNoOutgoingEdge is returned when no outgoing edge is found for a node.
	ErrNoOutgoingEdge = errors.New("no outgoing edge found for node")

	// ErrInvalidConditionResult is returned when a condition function returns an unmapped result.
	ErrInvalidConditionResult = errors.New("condition returned unmapped result")

	// ErrMaxIterationsExceeded is returned when the graph exceeds the maximum number of iterations.
	ErrMaxIterationsExceeded = errors.New("max iterations exceeded")
)

// Node represents a node in the message graph.
type Node struct {
	// Name is the unique identifier for the node.
	Name string

	// Function is the function associated with the node.
	// It takes a context and a slice of MessageContent as input and returns a slice of MessageContent and an error.
	Function func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error)
}

// Edge represents an edge in the message graph.
type Edge struct {
	// From is the name of the node from which the edge originates.
	From string

	// To is the name of the node to which the edge points.
	To string
}

// Reducer is a function that merges multiple state results into one.
type Reducer func(results [][]llms.MessageContent) []llms.MessageContent

// defaultReducer concatenates all message slices.
func defaultReducer(results [][]llms.MessageContent) []llms.MessageContent {
	var merged []llms.MessageContent
	for _, r := range results {
		merged = append(merged, r...)
	}
	return merged
}

// ConditionalEdge represents a conditional edge that routes based on state.
type ConditionalEdge struct {
	// From is the name of the node from which the edge originates.
	From string

	// Condition is a function that evaluates the current state and returns a routing key.
	Condition func(ctx context.Context, state []llms.MessageContent) string

	// Mapping maps routing keys returned by Condition to target node names.
	Mapping map[string]string
}

// nodeResult holds the result of a parallel node execution.
type nodeResult struct {
	state []llms.MessageContent
	err   error
}

// MessageGraph represents a message graph.
type MessageGraph struct {
	// nodes is a map of node names to their corresponding Node objects.
	nodes map[string]Node

	// edges is a slice of Edge objects representing the connections between nodes.
	edges []Edge

	// conditionalEdges is a map of source node names to their ConditionalEdge.
	conditionalEdges map[string]ConditionalEdge

	// entryPoint is the name of the entry point node in the graph.
	entryPoint string

	// maxIterations is the maximum number of iterations allowed before returning an error.
	maxIterations int

	// reducer is the function used to merge parallel execution results.
	reducer Reducer
}

// NewMessageGraph creates a new instance of MessageGraph.
func NewMessageGraph() *MessageGraph {
	return &MessageGraph{
		nodes:            make(map[string]Node),
		conditionalEdges: make(map[string]ConditionalEdge),
		maxIterations:    25,
		reducer:          defaultReducer,
	}
}

// SetMaxIterations sets the maximum number of iterations allowed before returning an error.
func (g *MessageGraph) SetMaxIterations(n int) {
	g.maxIterations = n
}

// SetReducer sets a custom reducer function for merging parallel execution results.
func (g *MessageGraph) SetReducer(fn Reducer) {
	g.reducer = fn
}

// AddNode adds a new node to the message graph with the given name and function.
func (g *MessageGraph) AddNode(name string, fn func(ctx context.Context, state []llms.MessageContent) ([]llms.MessageContent, error)) {
	g.nodes[name] = Node{
		Name:     name,
		Function: fn,
	}
}

// AddEdge adds a new edge to the message graph between the "from" and "to" nodes.
func (g *MessageGraph) AddEdge(from, to string) {
	g.edges = append(g.edges, Edge{
		From: from,
		To:   to,
	})
}

// AddConditionalEdges adds a conditional edge from a node.
// The condition function receives the current state and returns a routing key.
// The mapping maps routing keys to target node names.
//
// Example:
//
//	g.AddConditionalEdges("classify", routeByCategory, map[string]string{
//	    "refund":  "refund_handler",
//	    "billing": "billing_handler",
//	    "general": "general_handler",
//	})
func (g *MessageGraph) AddConditionalEdges(
	from string,
	condition func(ctx context.Context, state []llms.MessageContent) string,
	mapping map[string]string,
) {
	g.conditionalEdges[from] = ConditionalEdge{
		From:      from,
		Condition: condition,
		Mapping:   mapping,
	}
}

// SetEntryPoint sets the entry point node name for the message graph.
func (g *MessageGraph) SetEntryPoint(name string) {
	g.entryPoint = name
}

// Runnable represents a compiled message graph that can be invoked.
type Runnable struct {
	// graph is the underlying MessageGraph object.
	graph *MessageGraph
}

// Compile compiles the message graph and returns a Runnable instance.
// It returns an error if the entry point is not set.
func (g *MessageGraph) Compile() (*Runnable, error) {
	if g.entryPoint == "" {
		return nil, ErrEntryPointNotSet
	}

	return &Runnable{
		graph: g,
	}, nil
}

// collectNextNodes returns all target nodes from a given node.
func (r *Runnable) collectNextNodes(currentNode string, ctx context.Context, state []llms.MessageContent) ([]string, error) {
	var nextNodes []string

	// Check conditional edges first
	if condEdge, ok := r.graph.conditionalEdges[currentNode]; ok {
		result := condEdge.Condition(ctx, state)
		if target, ok := condEdge.Mapping[result]; ok {
			nextNodes = append(nextNodes, target)
		} else {
			return nil, fmt.Errorf("%w: %s (got %q)", ErrInvalidConditionResult, currentNode, result)
		}
	}

	// Collect all regular edges
	for _, edge := range r.graph.edges {
		if edge.From == currentNode {
			nextNodes = append(nextNodes, edge.To)
		}
	}

	return nextNodes, nil
}

// executeFanOut executes multiple nodes in parallel and merges their results.
func (r *Runnable) executeFanOut(ctx context.Context, state []llms.MessageContent, nodes []string) ([]llms.MessageContent, error) {
	results := make(chan nodeResult, len(nodes))
	var wg sync.WaitGroup

	for _, nodeName := range nodes {
		wg.Add(1)
		go func(name string) {
			defer wg.Done()

			node, ok := r.graph.nodes[name]
			if !ok {
				results <- nodeResult{err: fmt.Errorf("%w: %s", ErrNodeNotFound, name)}
				return
			}

			result, err := node.Function(ctx, state)
			results <- nodeResult{state: result, err: err}
		}(nodeName)
	}

	go func() {
		wg.Wait()
		close(results)
	}()

	var allResults [][]llms.MessageContent
	for res := range results {
		if res.err != nil {
			return nil, res.err
		}
		allResults = append(allResults, res.state)
	}

	return r.graph.reducer(allResults), nil
}

// findFanInNode finds the common target node that all parallel branches point to.
func (r *Runnable) findFanInNode(parallelNodes []string) string {
	targetCounts := make(map[string]int)

	for _, nodeName := range parallelNodes {
		for _, edge := range r.graph.edges {
			if edge.From == nodeName {
				targetCounts[edge.To]++
			}
		}
	}

	for target, count := range targetCounts {
		if count == len(parallelNodes) {
			return target
		}
	}

	return END
}

// Invoke executes the compiled message graph with the given input messages.
// It returns the resulting messages and an error if any occurs during the execution.
func (r *Runnable) Invoke(ctx context.Context, messages []llms.MessageContent) ([]llms.MessageContent, error) {
	state := messages
	currentNode := r.graph.entryPoint
	iterations := 0

	for {
		iterations++
		if iterations > r.graph.maxIterations {
			return nil, fmt.Errorf("%w: %d", ErrMaxIterationsExceeded, r.graph.maxIterations)
		}

		if currentNode == END {
			break
		}

		node, ok := r.graph.nodes[currentNode]
		if !ok {
			return nil, fmt.Errorf("%w: %s", ErrNodeNotFound, currentNode)
		}

		var err error
		state, err = node.Function(ctx, state)
		if err != nil {
			return nil, fmt.Errorf("error in node %s: %w", currentNode, err)
		}

		// Collect all next nodes
		nextNodes, err := r.collectNextNodes(currentNode, ctx, state)
		if err != nil {
			return nil, err
		}

		if len(nextNodes) == 0 {
			return nil, fmt.Errorf("%w: %s", ErrNoOutgoingEdge, currentNode)
		}

		if len(nextNodes) == 1 {
			// Single path - continue normally
			currentNode = nextNodes[0]
		} else {
			// Multiple paths - fan-out execution
			state, err = r.executeFanOut(ctx, state, nextNodes)
			if err != nil {
				return nil, err
			}
			currentNode = r.findFanInNode(nextNodes)
		}
	}

	return state, nil
}
